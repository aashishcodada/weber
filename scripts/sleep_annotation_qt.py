#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 20:47:50 2017
@author: Franz Weber

To run program, type
python sleep_annotation_qt.py "path/to/recording_file.pt"
"""

from PyQt5 import QtGui, QtCore
from PyQt5.QtWidgets import QFileDialog, QMainWindow, QApplication
import pyqtgraph as pg
import numpy as np
import os
import re
import torch
from tqdm import tqdm
import scipy.signal
from sklearn.preprocessing import RobustScaler
import argparse

def psd_welch(X, fs, df=1, chunk=25_000, verbose=True):
    N, T = X.shape
    assert df >= fs/T, f'df must be greater than frequency resolution {fs/T:.4f} Hz'

    freqs = np.fft.rfftfreq(int(fs//df), 1/fs)
    out = np.empty((N, len(freqs)), dtype=np.float32)

    checked_freqs = False
    itr = tqdm(range(0, N, chunk), desc='Computing PSD') if verbose else range(0, N, chunk)
    for start in itr:
        end = min(start + chunk, N)
        x = np.asarray(X[start:end], dtype=np.float32)
        wf, out[start:end] = scipy.signal.welch(x, fs=fs, nperseg=128/df)

        if not checked_freqs:
            assert (wf == freqs).all(), 'Frequency bins do not match expected {freqs}, got {wf}'
            checked_freqs = True
    return freqs, out

# Object holding the GUI window
class MainWindow(QMainWindow):
    def __init__(self, ppath, name):
        QMainWindow.__init__(self)

        self._init_common(ppath, name)
        self.load_recording_from_torch()
        self.gen_layout()
        self.plot_session()
        self.plot_brainstate()
        self.plot_eeg()
        self.plot_treck()

    @classmethod
    def from_tensors(cls, pt_data:torch.Tensor, pt_labels:torch.Tensor, name:str=''):
        self = cls.__new__(cls)
        QMainWindow.__init__(self)

        self._init_common(None, name)
        self.load_recording_from_torch(pt_data, pt_labels)
        self.gen_layout()
        self.plot_session()
        self.plot_brainstate()
        self.plot_eeg()
        self.plot_treck()
        return self

    def _init_common(self, ppath, name):
        self.index = 10
        self.ppath = ppath
        self.name  = name
        self.pcollect_index = False
        self.index_list = [self.index]
        self.tscale = 1
        self.tunit = 's'
        self.peeg2 = 0 # show EEG1 or EEG2?
        self.pemg2 = 0 # show EMG1 or EMG2?
        self.pplot_laser = False # show laser on raw EEG?
        self.plot_normalized_spectrum = False
        self.pbreak = False # status variable for marken breaks in recording
        self.break_index = np.zeros((2,), dtype='int')
        self.setGeometry( QtCore.QRect(100, 100 , 2000, 1000 ))
        self.show()

    def gen_layout(self):
        # live EEG inspection and Annotation
        self.graph_eeg = pg.PlotItem()
        self.graph_emg = pg.PlotItem()
        self.graph_ann = pg.PlotItem()

        self.view = pg.GraphicsView()
        self.lay  = pg.GraphicsLayout()
        self.lay_brainstate  = self.lay.addLayout()

        #what's annotated, laser, and current visited timepoint
        self.graph_treck = pg.PlotItem()
        self.lay_brainstate.addItem(self.graph_treck)
        self.lay_brainstate.nextRow()

        # color-coded brainstate
        self.graph_brainstate = self.lay_brainstate.addPlot()
        self.image_brainstate = pg.ImageItem()
        self.graph_brainstate.addItem(self.image_brainstate)
        self.lay_brainstate.nextRow()

        # add whole spectrogram
        # self.graph_spectrum contains the image image_spectrum
        self.graph_spectrum = self.lay_brainstate.addPlot()
        self.image_spectrum = pg.ImageItem()
        self.graph_spectrum.addItem(self.image_spectrum)
        self.lay_brainstate.nextRow()

        # EMG Amplitude
        self.graph_emgampl = self.lay_brainstate.addPlot()
        self.lay.nextRow()

        # Add live EEG and EMG
        self.lay.nextRow()
        self.lay.addItem(self.graph_eeg)
        self.lay.nextRow()
        self.lay.addItem(self.graph_emg)
        self.lay.nextRow()

        self.lay_ann = self.lay.addLayout()
        # add live spectrum
        self.graph_fft = self.lay_ann.addPlot()
        self.image_fft = pg.ImageItem()
        self.graph_fft.addItem(self.image_fft)
        self.lay_ann.nextRow()

        # add annotation
        self.lay_ann.addItem(self.graph_ann)

        # explanation how layout in QtMainWindow is organized:
        # https://srinikom.github.io/pyside-docs/PySide/QtGui/QMainWindow.html
        self.view.setCentralItem(self.lay)
        self.setCentralWidget(self.view)

        # mix colormaps
        # the old colormap which I've used till 05/30/19:
        # pos = np.array([0, 0.2, 0.4, 0.6, 0.8])
        # color = np.array(
        #    [[0, 255, 255, 255], [150, 0, 255, 255], [192, 192, 192, 255], (0, 0, 0, 255), (255, 255, 0, 255)],
        #    dtype=np.ubyte)

        # new colormap
        # color = np.array([[0, 0, 0, 200], [0, 255, 255, 200], [150, 0, 255, 200], [150, 150, 150, 200]], dtype=np.ubyte)

        color = np.array(["#790eff", "#ff00a2", "#001AFF", "#000000", "#6affff"]) # W, N1, N2, N3, R
        pos = np.linspace(0, 1, color.shape[0])
        cmap = pg.ColorMap(pos, color)
        self.lut_brainstate = cmap.getLookupTable(0, 1, color.shape[0])

        # pos = np.array([0., 0.05, .2, .4, .6, .9])
        # color = np.array([[0, 0, 0, 255], [0,0,128,255], [0,255,0,255], [255,255,0, 255], (255,165,0,255), (255,0,0, 255)], dtype=np.ubyte)
        # cmap = pg.ColorMap(pos, color)
        cmap = pg.colormap.get('viridis')
        self.lut_spectrum = cmap.getLookupTable(0.0, 1.0, 256)

    def cur_ifreq(self):
        # normalized spectrogram shows frequencies up to ~60 Hz, raw dB spectrogram up to ~25 Hz
        return self.ifreq_norm if self.plot_normalized_spectrum else self.ifreq

    def cur_freq_ticks(self):
        if self.plot_normalized_spectrum:
            return [[(0, '0'), (20, '20'), (40, '40'), (60, '60')]]
        return [[(0, '0'), (10, '10'), (20, '20')]]

    def plot_session(self, scale=1, scale_unit = 's'):
        """
        plot spectrogram and EMG amplitude for whole session
        """

        # clear plot and then reload ImageItem
        self.graph_spectrum.clear()
        self.image_spectrum = pg.ImageItem()
        self.graph_spectrum.addItem(self.image_spectrum)

        # scale image to seconds, minutes or hours
        ifreq = self.cur_ifreq()
        spec = self.eeg_spec[0:ifreq,:].T
        spec = 10*np.log10(spec+1e-12) # convert to dB with a floor of -120 dB
        if self.plot_normalized_spectrum:
            spec = RobustScaler().fit_transform(spec) # normalize each frequency bin to have median 0 and IQR 1
        self.image_spectrum.setImage(spec)
        self.image_spectrum.setLevels(
            (-2, 2) if self.plot_normalized_spectrum else (self.color_min, self.color_max)
        )
        # NEW:
        tr = QtGui.QTransform()
        tr.scale(self.fdt*scale, 1.0*self.fdx)
        self.image_spectrum.setTransform(tr)
        ###

        # mousescroll only allowed along x axis
        self.graph_spectrum.vb.setMouseEnabled(x=True, y=False)
        limits = {'xMin': -1*self.fdt*scale, 'xMax': self.ftime[-1]*scale, 'yMin': 0, 'yMax': self.freq[ifreq]}
        self.graph_spectrum.vb.setLimits(**limits)

        # label for y-axis
        ax = self.graph_spectrum.getAxis(name='left')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Freq', units='Hz', **labelStyle)
        ax.setTicks(self.cur_freq_ticks())
        # NEW:
        ax.setWidth(50)

        # colormap
        self.image_spectrum.setLookupTable(self.lut_spectrum)
        # link graph with self.graph_brainstate
        self.graph_spectrum.setXLink(self.graph_brainstate.vb)

        # plot EMG amplitude
        self.graph_emgampl.clear()
        self.graph_emgampl.plot(self.ftime*scale+scale*self.fdt/2.0, self.EMGAmpl)
        self.graph_emgampl.vb.setMouseEnabled(x=False, y=True)
        self.graph_emgampl.setXLink(self.graph_spectrum.vb)
        limits = {'xMin': 0, 'xMax': self.ftime[-1]*scale}
        self.graph_emgampl.vb.setLimits(**limits)
        # y-axis
        ax = self.graph_emgampl.getAxis(name='left')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('EMG Ampl.', units='V', **labelStyle)
        #NEW:
        ax.setWidth(50)
        # x-axis
        ax = self.graph_emgampl.getAxis(name='bottom')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Time', units=scale_unit, **labelStyle)

    def plot_brainstate(self, scale=1):

        # clear plot and then reload ImageItem
        self.graph_brainstate.clear()
        self.image_brainstate = pg.ImageItem()
        self.graph_brainstate.addItem(self.image_brainstate)

        # set image
        self.image_brainstate.setImage(self.M.T)
        #self.image_brainstate.scale(self.fdt*scale,1)
        # NEW:
        tr = QtGui.QTransform()
        tr.scale(self.fdt*scale, 1)
        self.image_brainstate.setTransform(tr)
        #####

        self.graph_brainstate.vb.setMouseEnabled(x=True, y=False)
        self.graph_brainstate.setXLink(self.graph_spectrum.vb)
        limits = {'xMin': -1*self.fdt*scale, 'xMax': self.ftime[-1]*scale, 'yMin': 0, 'yMax': 1}
        self.graph_brainstate.vb.setLimits(**limits)

        ax = self.graph_brainstate.getAxis(name='left')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Brainstate', units='', **labelStyle)
        ax.setTicks([[(0, ''), (1, '')]])
        #NEW:
        ax.setWidth(50)

        ax = self.graph_brainstate.getAxis(name='bottom')
        ax.setTicks([[]])

        self.image_brainstate.setLookupTable(self.lut_brainstate)
        #self.image_brainstate.setLevels([1, 5])
        self.image_brainstate.setLevels([0, 4])

    def plot_treck(self, scale=1):
        """
        plot laser, currently visited state and annotated states
        """
        self.graph_treck.clear()
        self.graph_treck.plot(self.ftime*scale, self.K[0:self.nbin]*0.5, pen=(150,150,150))
        if self.pplot_laser:
            self.graph_treck.plot(self.ftime*scale, self.laser, pen=(0,0,255))

        self.graph_treck.setXLink(self.graph_spectrum.vb)

        ax = self.graph_treck.getAxis(name='left')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Laser', units='', **labelStyle)
        ax.setTicks([[(0, ''), (1, '')]])
        limits = {'xMin': -1*self.fdt*scale, 'xMax': self.ftime[-1]*scale, 'yMin': -1.1, 'yMax': 1.1}
        self.graph_treck.vb.setLimits(**limits)
        # NEW:
        ax.setWidth(50)

        # remove ticks on x-axis
        ax = self.graph_treck.getAxis(name='bottom')
        ax.setTicks([[]])

        # plot supplmental signal; for example, rem-online detection
        if self.psuppl:
            self.graph_treck.plot(self.ftime * scale, self.suppl_treck * 0.3, pen=(255, 150, 150))

        self.graph_treck.vb.setMouseEnabled(x=True, y=False)

        # plot dark cycles
        self.graph_treck.plot(self.ftime, np.zeros((self.ftime.shape[0],)), pen=pg.mkPen(width=8, color='w'))
        for d in self.dark_cycle:
            a = int(d[0]/self.fdt)
            b = int(d[1]/self.fdt)
            self.graph_treck.plot(self.ftime[a:b+1]*scale, np.zeros((b-a+1,)), pen=pg.mkPen(width=8, color=(100, 100, 100)))

        # plot currently annotated point
        self.graph_treck.plot([self.ftime[self.index]*scale + 0.5*self.fdt*scale], [0.0], pen=(0, 0, 0), symbolPen=(255, 0, 0), symbolBrush=(255, 0, 0),
                        symbolSize=5)

    def plot_eeg(self):
        """
        plot current EEG, EMG, Spectrogram and Brainstate
        Note: the EEG that goes into the calculation of a single spectrogram time bin
        corresponds to the 5s window between the two "blue" points left and right
        to the center (blue) point.
        """

        # # the time as calculated by calculate_spectrum.m starts with '0'
        # # the first 2.5s bin is calculated based on 5s window. I think the "true"
        # # timepoint should therefore be the center of this window, i.e. 2.5s.
        # # That's why I add self.fdt (=2.5s);
        # timepoint = self.ftime[self.index] +self.fdt

        # self.twin = 2*self.fdt

        # n = int(np.round((self.twin+self.fdt/2)/self.dt))
        # i = int(np.round(timepoint / self.dt))
        # ii = np.arange(i-n, i+n+1)
        # t = np.arange(timepoint-n*self.dt, timepoint+n*self.dt+self.dt/2, self.dt)

        timepoint = self.ftime[self.index]
        n = int(self.fdt/self.dt)# number of indices corresponding to 2.5 windows on either side of the current timepoint
        i = int(timepoint / self.dt) # index of the current timepoint in the EEG/EMG data
        ii = np.arange(i-2*n, i+3*n+1) # indices for the EEG/
        t = ii*self.dt

        # EEG
        self.graph_eeg.clear()
        self.graph_eeg.setRange(xRange=(t[0],t[-1]), padding=None)
        self.graph_eeg.plot(t,self.EEG[ii])
        ax = self.graph_eeg.getAxis(name='left')
        # NEW:
        ax.setWidth(50)
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel(self.EEG_labels[self.eeg_pointer], units='norm. V', **labelStyle)
        self.graph_eeg.vb.setMouseEnabled(x=False, y=True)
        ax = self.graph_eeg.getAxis(name='bottom')
        ax.setTicks([[]])

        # plot laser
        if self.pplot_laser:
            self.graph_eeg.plot(t, self.laser_raw[ii]*self.eeg_amp*2, pen=(0,0,255))

        # EMG
        self.graph_emg.clear()
        self.graph_emg.setRange(xRange=(t[0],t[-1]), padding=None)
        self.graph_emg.plot(t,self.EMG[ii])
        ax = self.graph_emg.getAxis(name='left')
        # NEW:
        ax.setWidth(50)
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel(self.EMG_labels[self.emg_pointer], units='norm. V', **labelStyle)
        ax = self.graph_emg.getAxis(name='bottom')
        #labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        #ax.setLabel('Time', units='s', **labelStyle)
        #self.graph_emg.setXLink(vbox_eeg)
        self.graph_emg.vb.setMouseEnabled(x=False, y=True)

        # indices for life spectrogram and brain state
        n = 2 # int(self.twin/self.fdt)
        i = self.index
        ii = list(range(i-n,i+n+1))

        # Live spectrogram
        # clear image
        self.graph_fft.clear()
        self.image_fft = pg.ImageItem()
        self.graph_fft.addItem(self.image_fft)

        # set image
        ifreq = self.cur_ifreq()
        spec = self.eeg_spec[0:ifreq, :].T # transpose makes shape (n_time, n_freq)
        spec = 10*np.log10(spec+1e-12) # convert to dB with a floor of -120 dB
        if self.plot_normalized_spectrum:
            spec = RobustScaler().fit_transform(spec) # normalize each frequency bin to have median 0 and IQR 1
        spec = spec[ii, :]

        self.image_fft.setImage(spec) #, scale=[1, 1.0*self.fdx])
        self.image_fft.setLevels(
            (-2, 2) if self.plot_normalized_spectrum else (self.color_min, self.color_max)
        )
        # # NEW:
        tr = QtGui.QTransform()
        tr.scale(1, 1.0*self.fdx)
        self.image_fft.setTransform(tr)
        ###

        # set y-axis
        ax = self.graph_fft.getAxis(name='left')
        # NEW:
        ax.setWidth(50)
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Freq', units='Hz', **labelStyle)
        ax.setTicks(self.cur_freq_ticks())
        limits = {'yMin': 0, 'yMax': self.freq[ifreq]}
        self.graph_fft.vb.setLimits(**limits)

        # set x-axis
        ax = self.graph_fft.getAxis(name='bottom')
        ax.setTicks([[]])
        # set range
        self.image_fft.setLookupTable(self.lut_spectrum)
        self.graph_fft.vb.setMouseEnabled(x=False, y=False)

        # Sleep Stage annotation
        self.graph_ann.clear()
        # PlotItem inherits all functions from ViewBox; setRange is a method of ViewBox
        self.graph_ann.setRange(yRange=(0, 4), xRange=(0,5), padding=None)
        self.graph_ann.plot(np.arange(0,5)+0.5, self.M[0,ii], name = 'Ann', pen=(255,0,0), symbolPen='w')
        ax = self.graph_ann.getAxis(name='left')
        # NEW:
        ax.setWidth(50)
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('State', units='', **labelStyle)
        ax.setTicks([[(0, 'W'), (1, 'N1'), (2, 'N2'), (3, 'N3'), (4, 'R')]])

        ax = self.graph_ann.getAxis(name='bottom')
        #labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        #ax.setLabel('Set state', units='', **labelStyle)
        ax.setTicks([[]])
        self.graph_ann.vb.setMouseEnabled(x=False, y=False)

    def keyPressEvent(self, event):
        #print(event.key())
        # cursor to the right
        if event.key() == 16777236:
            if self.index < self.nbin-5:
                self.index += 1
            self.K[self.index] = 1
            self.plot_eeg()
            self.plot_treck(self.tscale)
            if self.pcollect_index == 1:
                self.index_list.append(self.index)
            else:
                self.index_list = [self.index]

        # cursor to the left
        elif event.key() == 16777234:
            if self.index >= 3:
                self.index -= 1
            self.K[self.index] = 1
            self.plot_eeg()
            self.plot_treck(self.tscale)
            if self.pcollect_index:
                self.index_list.append(self.index)
            else:
                self.index_list = [self.index]

        # r - REM
        elif event.key() == 82:
            self.M_old = self.M.copy()
            self.M[0,self.index_range()] = 1
            self.index_list = [self.index]
            self.pcollect_index = False
            self.plot_brainstate(self.tscale)
            self.plot_eeg()

        # w - Wake
        elif event.key() == 87:
            self.M_old = self.M.copy()
            self.M[0,self.index_range()] = 2
            self.index_list = [self.index]
            self.pcollect_index = False
            self.plot_eeg()
            self.plot_brainstate(self.tscale)

        # s or n - SWS/NREM
        elif event.key() == 78 or event.key() == 83:
            self.M_old = self.M.copy()
            self.M[0,self.index_range()] = 3
            self.index_list = [self.index]
            self.pcollect_index = False
            self.plot_eeg()
            self.plot_brainstate(self.tscale)

        # z - revert back to previous annotation
        elif event.key() == 90:
            self.M = self.M_old.copy()
            self.plot_eeg()
            self.plot_brainstate(self.tscale)

        # x - undefined state
        elif event.key() == QtCore.Qt.Key_X:
            #self.M[0,self.index] = 0
            self.M_old = self.M.copy()
            self.M[0,self.index_range()] = 0
            self.index_list = [self.index]
            self.pcollect_index = False
            self.plot_eeg()
            self.plot_brainstate(self.tscale)

        # o - load new recording
        elif event.key() == QtCore.Qt.Key_O:
            self.name = ''
            self.index = 10
            self.load_recording_from_torch()
            # self.gen_layout()
            self.graph_eeg.vb.enableAutoRange(axis='y')
            self.graph_emg.vb.enableAutoRange(axis='y')
            self.plot_session()
            self.plot_brainstate()
            self.plot_eeg()
            self.plot_treck()

        # space: once space is pressed collect indices starting from space that
        # are visited with cursor
        elif event.key() == 32:
            self.pcollect_index = True
            self.index_list = [self.index]

        # cursor down
        elif event.key() == 16777237:
            self.color_max -= 5
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        # cursor up
        elif event.key() == 16777235:
            self.color_max += 5
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        # minus
        elif event.key() == QtCore.Qt.Key_Minus:
            self.color_min -= 5
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        # equals
        elif event.key() == QtCore.Qt.Key_Equal:
            self.color_min += 5
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        # plus
        elif event.key() == QtCore.Qt.Key_Plus:
            self.color_min = -50
            self.color_max = 0
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        elif event.key() == QtCore.Qt.Key_Semicolon:
            self.plot_normalized_spectrum = not self.plot_normalized_spectrum
            self.plot_eeg()
            self.plot_session()

        # 1 - seconds scale
        elif event.key() == 49:
            self.tscale = 1.0
            self.tunit = 's'
            self.plot_session(scale=1, scale_unit='s')
            self.plot_brainstate(scale=1)
            self.plot_treck(scale=1)

        # 2 - mintues scale
        elif event.key() == 50:
            self.tscale = 1/60.0
            self.tunit = 'min'
            self.plot_session(scale=1/60.0, scale_unit='min')
            self.plot_brainstate(scale=1/60.0)
            self.plot_treck(scale=1/60.0)

        # 3 - hours scale
        elif event.key() == 51:
            self.tscale = 1/3600.0
            self.tunit = 'h'

            self.plot_session(scale=1/3600.0, scale_unit='h')
            self.plot_brainstate(scale=1/3600.0)
            self.plot_treck(scale=1/3600.0)

        # h - help
        elif event.key() == 72:
            self.print_help()

        # e - switch EEG channel
        elif event.key() == 69:
            self.lfp_pointer = -1
            num_eeg = len(self.EEG_list)
            if self.eeg_pointer < num_eeg-1:
                self.eeg_pointer += 1
            else:
                self.eeg_pointer = 0

            self.EEG = self.EEG_list[self.eeg_pointer]
            self.eeg_spec = self.eeg_spec_list[self.eeg_pointer]

            self.graph_eeg.vb.enableAutoRange(axis='y')
            self.plot_eeg()
            #self.plot_treck(self.tscale)
            self.plot_session(scale=self.tscale, scale_unit=self.tunit)

        # m - switch EMG channel
        elif event.key() == 77:
            num_emg = len(self.EMG_list)
            if self.emg_pointer < num_emg-1:
                self.emg_pointer += 1
            else:
                self.emg_pointer = 0

            self.EMG = self.EMG_list[self.emg_pointer]
            self.EMGAmpl = self.EMGAmpl_list[self.emg_pointer]

            self.graph_emg.vb.enableAutoRange(axis='y')
            self.plot_eeg()
            self.plot_session(scale=self.tscale, scale_unit=self.tunit)

        # y - reset EEG/EMG y-range to auto-fit the current time window
        elif event.key() == 89:
            self.graph_eeg.vb.enableAutoRange(axis='y')
            self.graph_emg.vb.enableAutoRange(axis='y')
            self.plot_eeg()

        # p - switch on/off laser [p]ulses
        elif event.key() == 80:
            if self.pplot_laser:
                self.pplot_laser = False
            else:
                self.pplot_laser = True
            self.plot_eeg()
            self.plot_treck(self.tscale)

        # l - turn on lfp channel
        elif event.key() == 76:
            self.eeg_pointer = -1
            if len(self.LFP_list) > 0:
                num_lfp = len(self.LFP_list)
                if self.lfp_pointer < num_lfp-1:
                    self.lfp_pointer += 1
                else:
                    self.lfp_pointer = 0
                self.EEG = self.LFP_list[self.lfp_pointer]
                self.graph_eeg.vb.enableAutoRange(axis='y')
                self.plot_eeg()

        elif event.key() == QtCore.Qt.Key_I:
            self.print_info()

        # $
        elif event.key() == QtCore.Qt.Key_Dollar:
            self.break_index[1] = len(self.K)-1
            if not self.pbreak:
                self.pbreak = True
            else:
                self.K[self.break_index[0]:self.break_index[1]+1] = -1
                self.pbreak = False
                self.plot_treck(scale=self.tscale)

        # ^
        elif event.key() == 94:
            self.break_index[0] = 0
            if not self.pbreak:
                self.pbreak = True
            else:
                self.K[self.break_index[0]:self.break_index[1]+1] = -1
                self.pbreak = False
                self.plot_treck(scale=self.tscale)

        # [ open break
        elif event.key() == 91:
            self.break_index[0] = int(self.index)
            if not self.pbreak:
                self.pbreak = True
            else:
                self.K[self.break_index[0]:self.break_index[1]+1] = -1
                self.pbreak = False
                self.plot_treck(scale=self.tscale)

        # ]
        elif event.key() == 93:
            self.break_index[1] = int(self.index)
            if not self.pbreak:
                self.pbreak = True
            else:
                self.K[self.break_index[0]:self.break_index[1]+1] = -1
                self.pbreak = False
                self.plot_treck(scale=self.tscale)

        event.accept()

    def index_range(self):
        if len(self.index_list) == 1:
            return self.index_list
        a = self.index_list[0]
        b = self.index_list[-1]
        if a<=b:
            return list(range(a,b+1))
        else:
            return list(range(b,a+1))

    def mousePressEvent(self, QMouseEvent):
        pos = QMouseEvent.pos()
        # mouse left double-click on Spectrogram, EMG, or treck, or brainstate:
        # jump to the clicked point
        if QMouseEvent.type() == QtCore.QEvent.MouseButtonDblClick:

            if self.graph_spectrum.sceneBoundingRect().contains(pos) \
            or self.graph_brainstate.sceneBoundingRect().contains(pos) \
            or self.graph_treck.sceneBoundingRect().contains(pos) or self.graph_emgampl.sceneBoundingRect().contains(pos):
                mousePoint = self.graph_spectrum.vb.mapSceneToView(pos)

                self.index = int(mousePoint.x()/(self.fdt*self.tscale))
                #self.index_list = [self.index]

                if self.pcollect_index:
                    self.index_list.append(self.index)
                else:
                    self.index_list = [self.index]

                #self.pcollect_index = True
                self.plot_eeg()
                self.plot_treck(self.tscale)

    def closeEvent(self, event):
        print("Closing...")

    def load_recording_from_torch(self, pt_data:torch.Tensor=None, pt_labels:torch.Tensor=None):
        FS:int = 128
        DF:float = 0.5

         # unlike in the original paradigm, all the infomration needed is in one file:
        if pt_data is None or pt_labels is None:
            if not self.name or not self.ppath:
                filepath = QFileDialog.getOpenFileName(self, "Choose Recording File", filter="Torch Files (*.pt *.pth)")[0]
                if not filepath:
                    print("No file selected. Exiting...")
                    self.close()
                (self.ppath, self.name) = os.path.split(filepath)
                print(f"Setting base folder {self.ppath} and recording {self.name}")

            patient:dict[str, torch.Tensor] = torch.load(os.path.join(self.ppath, self.name))
            pt_data, pt_labels = patient['DATA'], patient['LABEL']

        # set title for window
        self.setWindowTitle(self.name)
        n_clips, n_time, n_feats = pt_data.shape

        # load EEG (and EMG, but for now just make them identical)
        self.eeg_pointer = 0
        self.emg_pointer = 1
        self.EEG_list:list[np.ndarray] = list(pt_data.flatten(end_dim=1).numpy().T) # N,T,F tensor -> F-element list of NxT, ndarrays
        self.EMG_list:list[np.ndarray] = self.EEG_list # just make them identical for now

        self.EEG_labels = np.array([f'EMG{i+1}' for i in range(n_feats)])
        self.EMG_labels = np.array([f'EMG{i+1}' for i in range(n_feats)])
        custom_labels = np.array(['C3', 'C4', 'EMG', 'ECG', 'EOGL', 'EOGR'])
        self.EEG_labels[:len(custom_labels)] = custom_labels
        self.EMG_labels[:len(custom_labels)] = custom_labels

        self.EEG = self.EEG_list[self.eeg_pointer]
        self.EMG = self.EMG_list[self.emg_pointer]
        self.eeg_amp:float = np.median(np.abs(self.EEG)) # median of EEG signal to scale the laser signal

        # compute EEG spectrograms and load into object
        f_spec, spec = psd_welch(pt_data.permute(2,0,1).flatten(end_dim=1), fs=FS, df=DF) # -> (FxC, freqs) ndarray
        self.eeg_spec_list = list(spec.reshape(n_feats, n_clips, -1).transpose(0,2,1)) # -> F-element list of (freqs, C) ndarrays
        self.eeg_spec = self.eeg_spec_list[0]
        self.ftime = np.r_[:n_clips] * n_time / FS
        self.fdt = n_time / FS
        self.ifreq = np.where(f_spec<=25)[0][-1]
        self.ifreq_norm = np.where(f_spec<=60)[0][-1]
        self.fdx = DF
        self.mfreq = np.where((f_spec>=10) & (f_spec <= 500))[0]
        self.freq = f_spec

        # do the same for EMG,
        # self.emg_spec = self.eeg_spec # just make them identical for now
        self.EMGAmpl_list = [np.sqrt(mspec[self.mfreq,:].sum(axis=0)) for mspec in self.eeg_spec_list]
        self.EMGAmpl = self.EMGAmpl_list[0]

        # we don't have LFPs so just leave it blank
        self.lfp_pointer = -1
        self.LFP_list = []

        # time and frequency information
        self.nbin = len(self.ftime)
        self.SR = FS
        self.dt = 1.0 / FS
        self.fbin = n_time if n_time % 2 == 0 else n_time + 1

        # labels
        self.M = pt_labels.numpy()[np.newaxis, :]
        self.M_old = self.M.copy()
        self.K = np.zeros(self.nbin, dtype='int')

        # we don't have a or suppl. track, but initialize anyway
        self.laser = np.zeros(self.nbin)
        self.laser_raw = np.zeros(len(self.EEG))
        self.pplot_laser = False
        self.suppl_treck = []
        self.psuppl = False
        self.dark_cycle = [(0,0)]

        self.color_min = -40 # dB
        self.color_max = 0 # dB
        return

    def print_help(self):
        print("""
        usage

        to start run
        "python sleep_annotation_qt.py"
        or
        "python sleep_annotation_qt.py /folder/to/your/recording"

        key actions:
        h     -     print help
        r     -     REM
        w     -     Wake
        s|n   -     NREM
        x     -     set undefined state
        o     -     load new recording
        space -     set mark, next when you press r,w,s,or n all states between
                    space and the current time point will be set to the selected
                    state
        z     -     undo last annotation
        f     -     save sleep annotation
        1,2,3 -     second, minute, hour as time unit
        e     -     switch EEG channel
        m     -     switch EMG channel
        p     -     switch laser signal on/offÖ
        l     -     show and switch through LFP channels
        i     -     print content of info.txt file
        [     -     open break (piece of recording not considered for brain state
                    classification
        ]     -     close break
        ^     -     recording break starts at beginning
        $     -     recording break goes till end
        cursor left, right - go to left, right
        cursor up,down     - change color max limit of EEG spectrogram
        =, -               - change color min limit of EEG spectrogram (up, down respectively)
        +   -     reset color min/max limit of EEG spectrogram
        ;   -     toggle normalized spectrum (shows frequencies up to 60 Hz instead of 25 Hz)
        y   -     reset EEG/EMG y-range to auto-fit the current time window

        mouse actions:
        scroll on spectrogram: zoom in / out
        scroll on EMG Ampl.: Change Amplitude of EMG
        scroll on EEG,EMG: change y-range/amplitude; this range is kept fixed as you move
                    the cursor, press 'y' to go back to auto-fitting the current time window
        double-click on spectrum: jump to clicked time point
        """)

    def print_info(self):
        fid = open(os.path.join(self.ppath, self.name, 'info.txt'), 'rU')
        lines = fid.readlines()
        fid.close()

        print("")
        print("Content of info.txt file of recording %s." % self.name)
        for line in lines:
            if not re.match(r'^\s+$', line):
                print(line)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Launch the neural data viewer.")
    parser.add_argument(
        "path",
        nargs="?",
        default="",
        help="Path to a .pt file.",
    )
    args = parser.parse_args()
    ppath, name = os.path.split(args.path) if args.path else ('', '')

    app = QApplication([])
    w = MainWindow(ppath, name)
    w.show()
    app.exec_()

