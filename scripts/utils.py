import os
import pandas as pd
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import torch.utils.data as data
import torch.nn as nn
import json

# SEED SETTER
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

# DATALODER/DATASET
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


# COMPUTATIONS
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

# SAVING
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

# first used in exploration-022.ipynb to group clip-level arrays into per-patient sequences
def split_by_patient(pts:pd.DataFrame, *arrays:list|np.ndarray|torch.Tensor)->list[tuple]:
    """Group clip-level arrays into per-patient sequences.

    Parameters
    ----------
    pts : pandas.DataFrame
        Patient table ordered so that clips for each patient are contiguous.
    *arrays : list of np.ndarray
        List of clip-level arrays whose lengths are equal to the sum of `pts.n_good_clips`.

    Returns
    -------
    list[tuple]
        A list of tuples, where each tuple contains the patient-level sequences for the corresponding input arrays.
    """
    idxs = pts.n_good_clips.cumsum().values
    assert all(len(array) == idxs[-1] for array in arrays), "All input arrays must have the same length as the total number of clips."

    idxs = np.r_[0, idxs] # add 0 at the beginning to represent the start index of the first patient
    pt_list = [tuple(array[idxs[i]:idxs[i+1]] for array in arrays) for i in range(len(idxs)-1)]
    return pt_list
