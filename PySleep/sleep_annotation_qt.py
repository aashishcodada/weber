#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 20:47:50 2017
@author: Franz Weber

To run program, type
python sleep_annotation_qt.py "path/to/recording_folder"
"""

import sys
# exactly this combination of imports works with py2.7; otherwise problem importing
# pyqtgraph
from PyQt5 import QtGui, QtCore
from PyQt5.QtWidgets import QFileDialog, QMainWindow, QApplication
import pyqtgraph as pg
import numpy as np
import scipy.io as so
import os
import re
import h5py
import torch
import tqdm
import sleepy
import scipy.signal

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


def get_cycles(ppath, name):
    """
    extract the time points where dark/light periods start and end
    """
    act_dur = sleepy.get_infoparam(os.path.join(ppath, name, 'info.txt'), 'actual_duration')

    time_param = sleepy.get_infoparam(os.path.join(ppath, name, 'info.txt'), 'time')
    if len(time_param) == 0 or len(act_dur) == 0:
        return {'light': [(0,0)], 'dark': [(0,0)]}

    hour, mi, sec = [int(i) for i in re.split(':', time_param[0])]  ######start time
    #a = sleepy.get_infoparam(os.path.join(ppath, name, 'info.txt'), 'actual_duration')[0]
    a,b,c = [int(i[0:-1]) for i in re.split(':', act_dur[0])]            ######end time
    total_dur = a*3600 + b*60 + c

    # number of light/dark switches
    start_time = hour*3600 + mi*60 + sec
    end_time = start_time + total_dur
    seven_am = 7*3600
    seven_pm = 19*3600
    seven_am2 = 31*3600 # second day morning
    # start dark (early)



    if (start_time < seven_am):        ##Start before turning on the lights in the morning
        if end_time < seven_am:          ##end before turning on the lights in the morning
            nswitch=0
        else:
            remainder = end_time - seven_am    ##Not end before turning on the lights in the morning
            nswitch = 1 + int(np.floor(remainder)/(12*3600))
    # start light
    elif (start_time >= seven_am) and (start_time < seven_pm):   ## start After turning on the lights in the morning, and before turning off the lights at night.
        if end_time < seven_pm:                         ##  end before truring off the light in the evening
            nswitch = 0
        else:
            remainder = end_time - seven_pm            ##  end after truring off the light in the evening
            nswitch = 1 + int(np.floor(remainder)/(12*3600))
    else:                                              ## start  after truring off the light in the evening
        if end_time < seven_am2:                       ##end before turning on the lights in the morning
            nswitch=0
        else:
            remainder = end_time - seven_am2           ####end after turning on the lights in the morning
            nswitch = 1 + int(np.floor(remainder)/(12*3600))

    switch_points = [0]
    cycle = {'light': [], 'dark':[]}

    if hour >= 7 and hour < 19:
        # recording starts during light cycle
        a = 19*3600 - (hour*3600+mi*60+sec)
        for j in range(nswitch):
            switch_points.append(a+j*12*3600)
        for j in range(1, nswitch, 2):
            cycle['dark'].append(switch_points[j:j+2])
        for j in range(0, nswitch, 2):
            cycle['light'].append(switch_points[j:j+2])


        ####################################################################
        if cycle['light']!=[] and cycle['light'][-1][-1]< (total_dur-1):
            cycle['dark'].append([cycle['light'][-1][-1],int(total_dur)])
        #########################I use this to fix the bug we do recording cross the light switch off point #################

    elif hour < 7:
        # recording starts during in the earlier morning


        a = 7*3600 - (hour*3600+mi*60+sec)
        for j in range(nswitch):
            switch_points.append(a+j*12*3600)
        for j in range(0, nswitch, 2):
            cycle['dark'].append(switch_points[j:j+2])
        for j in range(1, nswitch, 2):
            cycle['light'].append(switch_points[j:j+2])
        ####################################################################
        if cycle['light'][-1][-1]< (total_dur-1):
            cycle['dark'].append([cycle['light'][-1][-1],int(total_dur)])
        #########################I use this to fix the bug we do long recording 08.15.22#################

    elif hour < 24:
        # recording starts after light switch off
        a = 31*3600 - (hour*3600+mi*60+sec)
        for j in range(nswitch):
            switch_points.append(a+j*12*3600)
        for j in range(0, nswitch, 2):
            cycle['dark'].append(switch_points[j:j+2])
        for j in range(1, nswitch, 2):
            cycle['light'].append(switch_points[j:j+2])

    return cycle



def load_stateidx(ppath, name, remidx):
    """ load the sleep state file of recording ppath/name
    @RETURN:
    M     -      sequency of sleep states
    """
    file = os.path.join(ppath, name, remidx)

    f = open(file, newline=None)
    lines = f.readlines()
    f.close()

    n = 0
    for l in lines:
        if re.match(r'\d', l):
            n = n+1

    M = np.zeros(n)
    K = np.zeros(n)

    i = 0
    for l in lines :

        if re.search(r'^\s+$', l) :
            continue
        if re.search(r'\s*#', l) :
            continue

        if re.match(r'\d+\s+-?\d+', l) :
            a = re.split(r'\s+', l)
            M[i] = int(a[0])
            K[i] = int(a[1])
            i += 1

    return M,K



def rewrite_remidx(M, K, remidx) :
    """
    rewrite_remidx(idx, states, ppath, name)
    replace the indices idx in the remidx file of recording name
    with the assignment given in states
    """

    #if mode == 0 :
    #    outfile = os.path.join(ppath, name, 'remidx_' + name + '.txt')
    #else :
    #    outfile = os.path.join(ppath, name, 'remidx_' + name + '_corr.txt')
    outfile = os.path.join(ppath, name, remidx)

    f = open(outfile, 'w')
    s = ["%d\t%d\n" % (i,j) for (i,j) in zip(M[0,:],K)]
    f.writelines(s)
    f.close()



def get_snr(ppath, name) :
    """
    read and return SR from file $ppath/$name/info.txt
    """
    fid = open(os.path.join(ppath, name, 'info.txt'), newline=None)
    lines = fid.readlines()
    fid.close()
    values = []
    for l in lines :
        a = re.search(r"^" + 'SR' + ":" + r"\s+(.*)", l)
        if a :
            values.append(a.group(1))
    return float(values[0])



def laser_start_end(laser, SR=1525.88, intval=5) :
    """laser_start_end(laser, SR=TDT_sampling_rate, intval=5 [s]) ...
    print start and end index of laser stimulation periods\
    returns the tuple (istart, iend), both indices are inclusive,\
    i.e. part of the sequence

    laser    -    laser, vector of 0s and 1s
    intval   -    min time interval [s] between two laser sequences
    """
    idx = np.nonzero(laser > 0.1)[0]
    if len(idx) == 0 :
        return ([], [])

    idx2 = np.nonzero(np.diff(idx)*(1./SR) > intval)[0]
    istart = np.hstack([idx[0], idx[idx2+1]])
    iend   = np.hstack([idx[idx2], idx[-1]])

    return (istart, iend)


def load_laser(ppath, name) :
    """load laser from ppath, name ...
    @RETURN: @laser, sequency of 0's and 1's """
    file = os.path.join(ppath, name, 'laser_'+name+'.mat')
    try:
        laser = np.array( h5py.File(file,'r').get('laser') )
    except:
        laser = so.loadmat(file)['laser']
    return np.squeeze(laser)


def load_trigger(ppath, name) :
    """load sleep-state detection signal
    recorded during closed loop stimulation
    from ppath, name ...
    @RETURN: @laser, sequency of 0's and 1's """
    file = os.path.join(ppath, name, 'rem_trig_'+name+'.mat')
    try:
        triggered = np.array( h5py.File(file,'r').get('rem_trig') )
    except:
        triggered = so.loadmat(file)['rem_trig']
    return np.squeeze(triggered)


def load_pull(ppath, name) :
    """load sleep-state detection signal
    recorded during closed loop stimulation
    from ppath, name ...
    @RETURN: @laser, sequency of 0's and 1's """
    file = os.path.join(ppath, name, 'pull_'+name+'.mat')
    try:
        triggered = np.array( h5py.File(file,'r').get('pull') )
    except:
        triggered = so.loadmat(file)['pull']
    return np.squeeze(triggered)


class Second(QMainWindow):
    def __init__(self, parent=None):
        super(Second, self).__init__(parent)


# Object holding the GUI window
class MainWindow(QMainWindow):
    def __init__(self, ppath, name, remidx):
        QMainWindow.__init__(self)
        #super(MainWindow, self).__init__()

        self.index = 10
        self.ppath = ppath
        self.name  = name
        self.remidx = ''
        if self.remidx == '':
            self.remidx = os.path.join(ppath, name, 'remidx_%s.txt' % name)
        else:
            self.remidx = remidx
        self.pcollect_index = False
        self.index_list = [self.index]
        self.tscale = 1
        self.tunit = 's'
        # show EEG1 or EEG2?
        self.peeg2 = 0
        # show EMG1 or EMG2?
        self.pemg2 = 0
        # show laser on raw EEG?
        self.pplot_laser = False
        # status variable for marken breaks in recording
        self.pbreak = False
        self.break_index = np.zeros((2,), dtype='int')
        self.setGeometry( QtCore.QRect(100, 100 , 2000, 1000 ))

        #--------------------------------------------------- Create a plot item;
        #-------- This is essentially your graph paper where your graph is drawn
        #self.graph = pg.PlotItem()

        #------------- Put your data inside PlotItem to get your actual plotting
        #self.graph.plot( self.dataPlot)

        #------------------------- You are going to show your graph paper inside
        #---------------------------------- the GraphicsView widget of Pyqtgraph
        #self.view = pg.GraphicsView()

        #--------------------------- if you are going to use multiple plot items
        #--------- in the same graphics view get layout and add items one by one
        #--------- for that uncomment bellow codes (1) ,(2) ,(3) and comment (4)
        #---------- self.lay  = pg.GraphicsLayout()                     #----(1)
        #---------- self.lay.addItem(self.graph)                        #----(2)
        #---------- self.view.setCentralItem(self.lay)                  #----(3)

        #-------------------------------- If you display only one graph use this
        #self.view.setCentralItem(self.graph)                #----(4)

        #---------------------------------------- Since we are using QMainWindow
        #--------------------------- put our view as CentralWidget in MainWindow
        #self.setCentralWidget(self.view)

        # draw in all data for the first time
        self.show()
        self.load_recording_from_torch()
        self.gen_layout()
        self.plot_session()
        self.plot_brainstate()
        self.plot_eeg()
        self.plot_treck()

        # initial setup for live EEG, EMG
        self.graph_eeg.setRange(yRange=(-500, 500),  padding=None)
        self.graph_emg.setRange(yRange=(-500, 500),  padding=None)

        # start video window:
        #self.video = Second(self)
        #self.video.show()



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



    def plot_session(self, scale=1, scale_unit = 's'):
        """
        plot spectrogram and EMG amplitude for whole session
        """

        # clear plot and then reload ImageItem
        self.graph_spectrum.clear()
        self.image_spectrum = pg.ImageItem()
        self.graph_spectrum.addItem(self.image_spectrum)

        # scale image to seconds, minutes or hours
        spec = self.eeg_spec[0:self.ifreq,:].T
        spec = 10*np.log10(spec+1e-12) # convert to dB with a floor of -120 dB
        self.image_spectrum.setImage(spec)
        self.image_spectrum.setLevels((self.color_min, self.color_max))
        # self.image_spectrum.scale(self.fdt*scale, 1.0*self.fdx)
        # NEW:
        tr = QtGui.QTransform()
        tr.scale(self.fdt*scale, 1.0*self.fdx)
        self.image_spectrum.setTransform(tr)
        ###

        # mousescroll only allowed along x axis
        self.graph_spectrum.vb.setMouseEnabled(x=True, y=False)
        limits = {'xMin': -1*self.fdt*scale, 'xMax': self.ftime[-1]*scale, 'yMin': 0, 'yMax': self.freq[self.ifreq]}
        self.graph_spectrum.vb.setLimits(**limits)

        # label for y-axis
        ax = self.graph_spectrum.getAxis(name='left')
        labelStyle = {'color': '#FFF', 'font-size': '12pt'}
        ax.setLabel('Freq', units='Hz', **labelStyle)
        ax.setTicks([[(0, '0'), (10, '10'), (20, '20')]])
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
        self.graph_eeg.vb.enableAutoRange(axis='y')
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
        self.graph_emg.vb.enableAutoRange(axis='y')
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
        spec = self.eeg_spec[0:self.ifreq,ii].T
        spec = 10*np.log10(spec+1e-12) # convert to dB with a floor of -120 dB
        self.image_fft.setImage(spec, scale=[1, 1.0*self.fdx])
        #self.image_fft.scale(1, 1.0*self.fdx)
        # NEW:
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
        ax.setTicks([[(0, '0'), (10, '10'), (20, '20')]])
        limits = {'yMin': 0, 'yMax': self.freq[self.ifreq]}
        self.graph_fft.vb.setLimits(**limits)

        # set x-axis
        ax = self.graph_fft.getAxis(name='bottom')
        ax.setTicks([[]])
        # set colormap and range
        self.image_fft.setLookupTable(self.lut_spectrum)
        self.graph_fft.vb.setMouseEnabled(x=False, y=False)
        self.image_fft.setLevels((self.color_min, self.color_max))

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

        # plus (or rather equals but whatever)
        elif event.key() == QtCore.Qt.Key_Equal:
            self.color_min += 5
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

        # plus (or rather equals but whatever)
        elif event.key() == QtCore.Qt.Key_Plus:
            self.color_min = -50
            self.color_max = 0
            self.image_spectrum.setLevels((self.color_min, self.color_max))
            self.image_fft.setLevels((self.color_min, self.color_max))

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

        # f - save file
        elif event.key() == 70:
            #rewrite_remidx(self.M, self.K, self.ppath, self.name, mode=0)
            rewrite_remidx(self.M, self.K, self.remidx)
            self.plot_brainstate(self.tscale)
            self.plot_eeg()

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

            self.plot_eeg()
            self.plot_session(scale=self.tscale, scale_unit=self.tunit)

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

        # *
        elif event.key() == 42:
            use_idx = np.where(self.K>=0)[0]
            print("Re-calculating sleep annotation")
            sleepy.sleep_state(self.ppath, self.name, th_delta_std=1, mu_std=0, sf=1, sf_delta=3, pwrite=1,
                               pplot=True, pemg=1, vmax=2.5, use_idx=use_idx)
            # reload sleep state
            K_old = self.K.copy()
            (A,self.K) = load_stateidx(self.ppath, self.name, self.remidx)

            # set undefined states to 4
            #A[np.where(A==0)] = 4
            # needs to be packed into 1 x nbin matrix for display
            self.M = np.zeros((1,self.nbin))
            self.M[0,:] = A[0:self.nbin]
            # backup for brainstate in case somethin goes wrong
            self.M_old = self.M.copy()
            self.K[np.where(K_old<0)] = -1
            self.plot_treck(scale=self.tscale)
            self.plot_session(scale=self.tscale, scale_unit=self.tunit)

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
        #rewrite_remidx(self.M, self.K, self.ppath, self.name, mode=0)
        # rewrite_remidx(self.M, self.K, self.remidx)


    def openFileNameDialog(self):
        fileDialog = QFileDialog(self)
        fileDialog.setOption(QFileDialog.ShowDirsOnly, True)
        name = fileDialog.getExistingDirectory(self, "Choose Recording Directory")
        (self.ppath, self.name) = os.path.split(name)
        print(f"Setting base folder {self.ppath} and recording {self.name}")
        self.remidx = os.path.join(self.ppath, self.name, 'remidx_' + self.name + '.txt')


    def load_recording_from_torch(self):
        FS:int = 128
        DF:float = 0.5

         # unlike in the original paradigm, all the infomration needed is in one file:
        if self.name == '':
            name = QFileDialog.getOpenFileName(self, "Choose Recording File", filter="Torch Files (*.pt *.pth)")[0]
            (self.ppath, self.name) = os.path.split(name)
            print(f"Setting base folder {self.ppath} and recording {self.name}")
            # self.remidx = os.path.join(self.ppath, self.name, 'remidx_' + self.name + '.txt')

        # set title for window
        self.setWindowTitle(self.name)
        patient:dict[str, torch.Tensor] = torch.load(os.path.join(self.ppath, self.name))
        pt_data, pt_labels = patient['DATA'], patient['LABEL']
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


    def load_recording(self):
        """
        load recording: spectrograms, EEG, EMG, time information etc.
        """
        if self.name == '':
            self.openFileNameDialog()
        # set title for window
        self.setWindowTitle(self.name)

        # load EEG/EMGx
        self.eeg_pointer = 0
        self.emg_pointer = 0
        self.EEG_list = []
        self.EMG_list = []
        self.EMGAmpl_list = []

        self.eeg_spec_list = []
        #self.eeg_amp_list = []

        # load EEG1 and EMG1
        try:
            EEG1 = np.squeeze(so.loadmat(os.path.join(self.ppath, self.name, 'EEG.mat'))['EEG']).astype(np.float32)
        except:
            EEGfile = h5py.File(os.path.join(self.ppath, self.name, 'EEG.mat'), 'r+')
            EEG1 = np.squeeze(EEGfile['EEG'])
            EEGfile.close()
        #w0 = 1/500
        #w1 = 50 / 500
        #EEG1 = sleepy.my_bpfilter(EEG1, w0, w1)
        self.EEG_list.append(EEG1)

        try:
            EMG1 = np.squeeze(so.loadmat(os.path.join(self.ppath, self.name, 'EMG.mat'))['EMG']).astype(np.float32)
        except:
            EMGfile = h5py.File(os.path.join(self.ppath, self.name, 'EMG.mat'), 'r+')
            EMG1 = np.squeeze(EMGfile['EMG'])
            EMGfile.close()
        self.EMG_list.append(EMG1)
        # if existing, also load EEG2 and EMG2
        if os.path.isfile(os.path.join(self.ppath, self.name, 'EEG2.mat')):
            EEG2 = np.squeeze(so.loadmat(os.path.join(self.ppath, self.name, 'EEG2.mat'))['EEG2']).astype(np.float32)
            self.EEG_list.append(EEG2)

        # and the same for EMG2
        if os.path.isfile(os.path.join(self.ppath, self.name, 'EMG2.mat')):
            EMG2 = np.squeeze(so.loadmat(os.path.join(self.ppath, self.name, 'EMG2.mat'))['EMG2']).astype(np.float32)
            self.EMG_list.append(EMG2)

        self.EEG = self.EEG_list[0]
        self.EMG = self.EMG_list[0]

        # median of EEG signal to scale the laser signal
        self.eeg_amp = np.median(np.abs(self.EEG))

        # load spectrogram / EMG amplitude
        if not(os.path.isfile(os.path.join(self.ppath, self.name, 'sp_' + self.name + '.mat'))):
            # spectrogram does not exist, generate it
            sleepy.calculate_spectrum(self.ppath, self.name, fres=0.5)
            print("Calculating spectrogram for recording %s\n" % self.name)

        spec = so.loadmat(os.path.join(self.ppath, self.name, 'sp_' + self.name + '.mat'))
        self.eeg_spec_list.append(spec['SP'])
        if 'SP2' in spec:
            self.eeg_spec_list.append(spec['SP2'])
        #else:
        #    self.eeg_spec_list.append(spec['SP'])
        self.eeg_spec = self.eeg_spec_list[0]

        self.ftime = spec['t'][0]
        self.fdt = spec['dt'][0][0]
        freq = np.squeeze(spec['freq'])
        self.ifreq = np.where(freq <= 25)[0][-1]
        self.fdx = freq[1]-freq[0]
        self.mfreq = np.where((freq>=10) & (freq <= 500))[0]
        self.freq = freq #correct

        self.emg_spec = so.loadmat(os.path.join(self.ppath, self.name, 'msp_' + self.name + '.mat'))
        EMGAmpl1 = np.sqrt(self.emg_spec['mSP'][self.mfreq,:].sum(axis=0))
        self.EMGAmpl_list.append(EMGAmpl1)
        if 'mSP2' in self.emg_spec:
            EMGAmpl2 = np.sqrt(self.emg_spec['mSP2'][self.mfreq,:].sum(axis=0))
            self.EMGAmpl_list.append(EMGAmpl2)
        #else:
        #    self.EMGAmpl_list.append(EMGAmpl1)
        self.EMGAmpl = self.EMGAmpl_list[0]

        # load LFP signals
        # get all LFP files
        self.lfp_pointer = -1
        self.LFP_list = []
        lfp_files = [f for f in os.listdir(os.path.join(self.ppath, self.name)) if re.match('^LFP', f)]

        lfp_files.sort()
        if len(lfp_files) > 0:
            self.lfp_pointer = -1
            for f in lfp_files:
                key = re.split('\\.', f)[0]
                try:
                    LFP = so.loadmat(os.path.join(self.ppath, self.name, f), squeeze_me=True)[key]
                except:
                    fid = h5py.File(os.path.join(self.ppath, self.name, f), 'r+')
                    LFP = np.squeeze(fid['LFP'])
                    fid.close()

                self.LFP_list.append(LFP)
            #self.LFP_list.append((self.LFP_list[0]-self.LFP_list[1]))

        # set time bins, sampling rates etc.
        self.nbin = len(self.ftime) #number of bins in fourier time
        self.SR = get_snr(self.ppath, self.name)
        self.dt = 1/self.SR
        self.fbin = np.round((1/self.dt) * self.fdt) # number of sampled point for one fourier bin
        if self.fbin % 2 == 1:
            self.fbin += 1

        # load brain state
        #if not(os.path.isfile(os.path.join(self.ppath, self.name, 'remidx_' + self.name + '.txt'))):
        if not(os.path.isfile(os.path.join(self.ppath, self.name, self.remidx))):
            # predict brain state
            M,S = sleepy.sleep_state(self.ppath, self.name, pwrite=1, pplot=0)
        (A,self.K) = load_stateidx(self.ppath, self.name, self.remidx)
        # set undefined states to 4
        #A[np.where(A==0)] = 4
        # needs to be packed into 1 x nbin matrix for display
        self.M = np.zeros((1,self.nbin))
        if A.shape[0] < self.nbin:
            A = np.pad(A, (0, self.nbin - len(A)), mode='constant', constant_values=0)
            self.K = np.pad(self.K, (0, self.nbin - len(self.K)), mode='constant', constant_values=0)


        self.M[0,:] = A[0:self.nbin]
        # backup for brainstate in case somethin goes wrong
        self.M_old = self.M.copy()

        # load laser
        # laser signal in brainstate time
        self.laser = np.zeros((self.nbin,))
        # plot laser?
        self.pplot_laser = False
        # supplementary treck signal; for exampal trigger signal from REM-online detection
        self.suppl_treck = []
        self.psuppl = False
        if os.path.isfile(os.path.join(self.ppath, self.name, 'laser_' + self.name + '.mat')):
            lsr = load_laser(self.ppath, self.name)
            (start_idx, end_idx) = laser_start_end(lsr)
            # laser signal in EEG time
            self.laser_raw = lsr
            self.pplot_laser = True

            if len(start_idx) > 0:
                for (i,j) in zip(start_idx, end_idx) :
                    i = int(np.round(i/self.fbin))
                    j = int(np.round(j/self.fbin))
                    self.laser[i:j+1] = 1
            # recording with REM online: ####
            if os.path.isfile(os.path.join(self.ppath, self.name, 'rem_trig_' + self.name + '.mat')):
                self.psuppl = True
                self.suppl_treck = np.zeros((self.nbin,))
                trig = load_trigger(self.ppath, self.name)
                (start_idx, end_idx) = laser_start_end(trig)
                if len(start_idx) > 0:
                    for (i, j) in zip(start_idx, end_idx):
                        i = int(np.round(i / self.fbin))
                        j = int(np.round(j / self.fbin))
                        self.suppl_treck[i:j + 1] = 1
            # REM deprivation
        elif os.path.isfile(os.path.join(self.ppath, self.name, 'pull_' + self.name + '.mat')):
            self.psuppl = True
            self.suppl_treck = np.zeros((self.nbin,))
            trig = load_pull(self.ppath, self.name)
            (start_idx, end_idx) = laser_start_end(trig)
            if len(start_idx) > 0:
                for (i, j) in zip(start_idx, end_idx):
                    i = int(np.round(i / self.fbin))
                    j = int(np.round(j / self.fbin))
                    self.suppl_treck[i:j + 1] = 1
            ##################################
        else:
            self.laser_raw = np.zeros((len(self.EEG),), dtype='int8')

        # load information of light/dark cycles
        self.dark_cycle = get_cycles(self.ppath, self.name)['dark']

        # max color for spectrogram
        self.color_max = np.max(self.eeg_spec)
        self.EEG_labels = np.array([f'EMG{i+1}' for i in range(len(self.EEG_list))])
        self.EMG_labels = np.array([f'EMG{i+1}' for i in range(len(self.EMG_list))])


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
        space -     set mark, next when you press r,w,s,or n all states between
                    space and the current time point will be set to the selected
                    state
        z     -     undo last annotation
        f     -     save sleep annotation
        1,2,3 -     second, minute, hour as time unit
        e     -     switch EEG channel
        m     -     switch EMG channel
        p     -     switch laser signal on/off
        l     -     show and switch through LFP channels
        i     -     print content of info.txt file
        [     -     open break (piece of recording not considered for brain state
                    classification
        ]     -     close break
        ^     -     recording break starts at beginning
        $     -     recording break goes till end
        *     -     redo automatic brain state classification
        cursor left, right - go to left, right
        cursor up,down     - change color max limit of EEG spectrogram
        =, -               - change color min limit of EEG spectrogram (up, down respectively)
        +    -     reset color min/max limit of EEG spectrogram

        mouse actions:
        scroll on spectrogram: zoom in / out
        scroll on EMG Ampl.: Change Amplitude of EMG
        scroll on EEG,EMG: change amplitude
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


params = sys.argv[1:]
if (len(params) == 0) :
    ppath = ''
    name = ''
    remidx = ''
elif len(params) == 1:
    if re.match(r'.*\/$', params[0]):
        params[0] = params[0][:-1]

    if os.path.isdir(params[0]):
        (ppath, name) = os.path.split(params[0])
        remidx = 'remidx_' + name + '.txt'
    else:
        (folder, remidx) = os.path.split(params[0])
        (ppath, name) = os.path.split(folder)


print('Starting program for recording %s with annotation file %s' % (name, remidx))

app = QApplication([])
w = MainWindow(ppath, name, remidx)
w.show()
app.exec_()

