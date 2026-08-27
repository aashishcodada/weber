import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.signal as sig
import torch
from torch import nn
from torch.utils import data
from tqdm import tqdm


# region SEED SETTER
def set_seed(seed=1234):
    """
    Set random seed for reproducibility.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

# region DATALODER/DATASET
class TrajectoryDataset(data.Dataset):
    def __init__(self, trajectories:list[np.ndarray], seqlen:int):
        self.trajectories = [torch.from_numpy(traj).float() for traj in trajectories]
        self.seqlen = seqlen

        counts = [max(0, len(traj) - self.seqlen) for traj in self.trajectories]
        self.cumulative = np.cumsum([0] + counts)

    def __len__(self):
        return self.cumulative[-1]

    def __getitem__(self, idx):
        tid = int(np.searchsorted(self.cumulative, idx, side='right')) - 1
        start = idx - self.cumulative[tid]
        traj = self.trajectories[tid]

        x_t = traj[start]
        y_seq = traj[start+1 : start+1+self.seqlen]
        return x_t, y_seq

class EagerSubjDataset(data.Dataset):
    def __init__(self, df, n_workers=16, dir='processed4', n_feats=9):
        """
        Dataset class that loads all patient data files in 'data/{dir}/' into memory CONCURRENTLY!! Filters out
        samples with label -1. Much faster compared to sequential loading in Colab, not as much so locally.

        :param df: DataFrame containing columns 'nsrrid' and 'n_good_clips', which are used to load the corresponding
        .pt files from 'data/{dir}/' and to calculate the total number of clips.
        :type df: pd.DataFrame
        """
        self.df = df.reset_index(drop=True)
        ends = self.df.n_good_clips.cumsum().values
        nsrrids = self.df.nsrrid.values
        n_clips = ends[-1]

        self.labels = torch.empty(n_clips, dtype=torch.long)
        self.data = torch.empty(n_clips, 384, n_feats, dtype=torch.float32)

        def load_into(nsrrid, end):
            retries = 5
            for i in range(retries):
                try:
                    pt = torch.load(f'data/{dir}/{nsrrid}.pt')
                except OSError:
                    print(f'Failed loading patient {nsrrid}, retrying (attempt {i+1})')
                    if i == retries - 1:
                        raise
            l_all, d = pt['LABEL'], pt['DATA']
            l_all, d = l_all[l_all!=-1], d[l_all!=-1]  # filter out clips with label -1
            assert l_all.shape[0] == d.shape[0], "labels and data must have the same number of clips"
            self.labels[end-l_all.shape[0]:end] = l_all
            self.data[end-d.shape[0]:end] = d

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(load_into, nsrrid, end):nsrrid for nsrrid, end in zip(nsrrids, ends)}
            for f in tqdm(as_completed(futures), total=len(futures), desc="Loading"):
                f.result()  # re-raise exceptions if any

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# first used in exploration-022.ipynb to group clip-level arrays into per-patient sequences
def split_by_patient(
    pts: pd.DataFrame,
    *arrays: np.ndarray | torch.Tensor,
    skip: int = 1,
) -> list[tuple]:
    """
    Slice contiguous clip-level arrays into per-patient chunks.

    Each input array is indexed [0 .. N_clips) with patients stored
    contiguously; boundaries come from the cumulative sum of
    `pts.n_good_clips`. Every array is sliced at the same boundaries so
    the per-patient pieces stay aligned across arrays.

    Parameters
    ----------
    pts : pandas.DataFrame
        Patient table with an `n_good_clips` column, ordered so each
        patient's clips are contiguous. Row order defines patient order
        in the output.
    *arrays : np.ndarray or torch.Tensor
        Clip-level arrays, each of length `ceil(N_clips / skip)` where
        `N_clips = pts.n_good_clips.sum()`. All arrays must share this
        length (checked).
    skip : int, default 1
        Subsampling stride already applied to `arrays`. Patient
        boundaries are divided by `skip` so they land on the subsampled
        index grid. Use 1 if arrays are not subsampled.

    Returns
    -------
    list[tuple]
        One tuple per patient, each holding that patient's slice from every array — `[(a0, b0), (a1, b1), ...]`.

    """
    idxs = pts.n_good_clips.cumsum().values
    assert all(len(array) == (idxs[-1]-1)//skip+1 for array in arrays), (
        "All input arrays must have the same length as the total number of clips (after accounting for skip), "
        f" got {[len(array) for array in arrays]} with expected length {(idxs[-1]-1)//skip+1}"
    )

    idxs = np.r_[0, idxs] # add 0 at the beginning to represent the start index of the first patient
    pt_list = [tuple(array[idxs[i]//skip:idxs[i+1]//skip] for array in arrays) for i in range(len(idxs)-1)]
    return pt_list

# region COMPUTATIONS
@torch.no_grad()
def get_cnns(dat, model, out_channels=256, device=None):
    """
    get convolutional features for given data and model

    :type dat: torch.Tensor | torch.utils.data.Dataset
    :param dat: input data, either as a tensor of shape (n_samples, seq_len, n_features) or as a
    Dataset that can be loaded into a DataLoader
    :type model: nn.Module
    :param model: trained model containing a CNN layer, used to extract convolutional features
    :type out_channels: int
    :param out_channels: number of output channels in the convolutional features (default: 256)
    :return: tensor of shape (n_samples, out_channels) containing convolutional features for each input sample
    :rtype: torch.Tensor
    """
    dl = torch.utils.data.DataLoader(dat, batch_size=4096, shuffle=False)
    preds = torch.empty((len(dat), out_channels))
    idx = 0
    for X in tqdm(dl, 'Processing CNNs'):
        X = X.permute(0, 2, 1)
        y = model.cnn(X.to(device)).squeeze(-1)
        preds[idx:idx+y.shape[0]] = y.cpu()
        idx += y.shape[0]
    return preds

@torch.no_grad()
def get_vae_latents(dat, model, out_channels=16, device=None):
    """
    get VAE latent features for given data and model

    :type dat: torch.Tensor | torch.utils.data.Dataset
    :param dat: input data, either as a tensor of shape (n_samples, seq_len, n_features) or as a
    Dataset that can be loaded into a DataLoader
    :type model: arch.ResCNNVAE
    :param model: trained model containing a CNN layer, used to extract convolutional features
    :type out_channels: int
    :param out_channels: number of output channels in the convolutional features (default: 256)
    :type device: torch.device | str
    :param device: device to perform computations on (e.g., 'cuda' or 'cpu')
    :return: tensor of shape (n_samples, out_channels) containing convolutional features for each input sample
    :rtype: torch.Tensor
    """
    dl = torch.utils.data.DataLoader(dat, batch_size=4096, shuffle=False)
    preds = torch.empty((len(dat), out_channels))
    idx = 0
    for X in tqdm(dl, 'Processing VAE latents'):
        X = X.permute(0, 2, 1)
        y = model.cnn(X.to(device)).squeeze(-1)
        mu = model.fc_mu(y)
        preds[idx:idx+y.shape[0]] = mu.cpu()
        idx += y.shape[0]
    return preds

@torch.no_grad()
def get_rnn_dynamics(dat:list[tuple[torch.Tensor, ...]], model:nn.Module, out_channel:int=2, device:torch.device|str=None):
    """
    get RNN hidden state dynamics for given data and model

    :type dat: list
    :param dat: list of patient-level sequences, where each sequence is a tuple containing the data at index 0
    :type model: nn.Module
    :param model: trained stage 2 model w/ a `model.rnn` layer, used to extract hidden state dynamics
    :type out_channel: int
    :param out_channel: number of output channels in the hidden state dynamics (default: 2)
    :type device: torch.device | str
    :param device: device to perform computations on (e.g., 'cuda' or 'cpu')
    :return: tensor of shape (n_samples, out_channel) containing hidden state dynamics for each input sample, where n_samples is the total number of clips across all patient sequences
    :rtype: torch.Tensor
    """

    Xdyn = torch.empty(sum(len(rec[0]) for rec in dat), out_channel)
    idx=0
    for (rec,) in tqdm(dat, desc='RNN dynamics'):
        rec_dyn, _ = model.rnn(rec.to(device))
        Xdyn[idx:idx+rec_dyn.shape[0]] = rec_dyn.cpu()
        idx += rec_dyn.shape[0]
    return Xdyn

# region SIGNAL PROCESSING
def smooth(x, w):
    """
    Smooth a time series using a moving average with window size w, such that
    output y_i = (x_{i-w+1} + ... + x_i) / w. To handle the initial points where i < w,
    we pad the input by repeating the first value.

    :type x: np.ndarray
    :param x: input time series to be smoothed
    :type w: int
    :param w: window size for the moving average
    :return: smoothed time series of same shape as input
    :rtype: np.ndarray
    """

    x = np.r_[[x[0]] * (w-1), x] # pad by repeating first value to handle initial points
    kernel = np.ones(w) / w
    kernel = kernel.reshape((-1,) + (1,) * (x.ndim - 1))
    return sig.convolve(x, kernel, mode='valid') # smoooooth

def ac_fft(x, nlags):
    """
    Autocorrelation using FFT.

    Wiener–Khinchin theorem: the autocorrelation is equal to
    the inverse FFT of the power spectrum (FFT of the signal times its complex conjugate)
    """
    f = np.fft.rfft(x, n=2*len(x)) # zero-pad to avoid circular autocorrelation
    autocorr = np.fft.irfft(f * np.conj(f))[:nlags] # take only the first nlags
    autocorr /= autocorr[0] # normalize
    return autocorr

def get_hr(clip:np.ndarray)->float:
    """
    Estimate heart rate from a clip of ECG data using autocorrelation.
    """
    BPM_MIN = 40 # minimum plausible heart rate in beats per minute
    BPM_MAX = 150 # maximum plausible heart rate in beats per minute
    FS = 128 # sampling frequency in Hz
    ORDER = 4 # order of Butterworth bandpass filter
    FMIN = 10 # minimum frequency for bandpass filter in Hz, set to capture typical QRS complex frequencies
    FMAX = 50 # maximum frequency for bandpass filter in Hz
    HMIN = 0.1 # minimum height of peaks in autocorrelation to filter out noise

    sos = sig.butter(ORDER, [FMIN, FMAX], btype='bandpass', fs=FS, output='sos')
    filtered = sig.sosfiltfilt(sos, clip) # bandpass filter to isolate QRS complex
    autocorr = ac_fft(filtered, nlags=int(60*FS/BPM_MIN)) # get autocorrelation up to max HR period
    pks, _ = sig.find_peaks(autocorr, height=HMIN, distance=60*FS/BPM_MAX) # find peaks in autocorr, with min distance corresponding to max HR
    pks_filt = pks[pks>60*FS/BPM_MAX]
    return 60*FS/pks_filt[0] if len(pks_filt) > 0 else np.nan # convert lag of first valid peak to BPM, or return NaN if no valid peaks

def psd(X, fs, chunk=25_000):
    N, T = X.shape
    freqs = np.fft.rfftfreq(T, 1/fs)
    window = np.hanning(T).astype(np.float32)
    win_pow = np.mean(window**2)

    out = np.empty((N, len(freqs)), dtype=np.float32)
    for start in tqdm(range(0, N, chunk), desc='Computing PSD'):
        end = min(start + chunk, N)
        x = np.asarray(X[start:end], dtype=np.float32)
        x = x - x.mean(axis=-1, keepdims=True)
        fft = np.fft.rfft(x * window, axis=1)
        out[start:end] = (np.abs(fft)**2) / (T * win_pow*fs)

    out[:, 1:-1] *= 2 # correct for dropped negative freqs
    return freqs, out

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
        wf, out[start:end] = sig.welch(x, fs=fs, nperseg=128/df)

        if not checked_freqs:
            assert (wf == freqs).all(), 'Frequency bins do not match expected {freqs}, got {wf}'
            checked_freqs = True
    return freqs, out

def bandpower(X, band, fs:int, chunk_size:int=25_000, dtype=np.float32)->np.ndarray:
    """
    Compute absolute band power for a 2D array of time series data.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_timepoints)
        Input time series data.
    band : tuple of float
        Frequency band for which to compute power, given as (low_freq, high_freq).
    fs : float
        Sampling frequency of the time series data in Hz.

    chunk_size : int, optional
        Number of samples to process in each chunk when computing power. Default is 25,000.
    dtype : data-type, optional
        Desired data type for computations. Default is np.float32.

    Returns
    -------
    out : ndarray, shape (n_samples,)
        Relative band power for each sample, computed as the ratio of power in the specified band to total power in the normalization band.
    """
    N, T = X.shape
    freqs = np.fft.rfftfreq(T, d=1/fs)
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    window = np.hanning(T).astype(dtype)
    win_power_correction = np.mean(window ** 2) # find power of window to divide out later

    out = np.empty(N, dtype=dtype)
    for start in tqdm(range(0, N, chunk_size), desc='Computing bandpower'):
        stop = min(start + chunk_size, N)
        x = np.asarray(X[start:stop], dtype=dtype)
        x = x - x.mean(axis=1, keepdims=True)

        fft = np.fft.rfft(x * window, axis=1)
        psd = (np.abs(fft) ** 2) / (fs * T * win_power_correction)
        psd[:, 1:-1] *= 2

        delta_power = np.trapezoid(psd[:, band_mask], freqs[band_mask], axis=-1)
        out[start:stop] = delta_power

    return out

# region SAVING
def save_results(model, curves, model_name, save_dir, save_json=True):
    save_path = os.path.join(save_dir, model_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    statedict = model.state_dict() if isinstance(model, nn.Module) else model
    torch.save(statedict, save_path+'.pth')
    print(f"Model {model_name} saved to {save_path+'.pth'}")

    if save_json:
        with open(save_path+'.json', 'w') as f:
            json.dump(curves, f)
    print(f"Training and validation loss curves saved to {save_path+'.json'}")
