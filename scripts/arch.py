import copy

import torch
import torch.nn.functional as F
from torch import nn


# region ResCNN architecture
class ResCNN(nn.Module):
    def __init__(self, input_size=9, hidden_size=64, kernel_size=5, output_size=5):
        super().__init__()
        self.cnn = nn.Sequential(
            DownsampleBlock(input_size, hidden_size, kernel_size), # 9x384->64x192
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size), # 64x192->64x96
            ResBlock(hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size), # 64x96->64x48
            ResBlock(hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size), # 64x48->64x24
            nn.AdaptiveAvgPool1d(1), # 64x24 -> 64x1
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Linear(hidden_size//2, output_size)
        )
    def forward(self, x):
        x = x.permute(0, 2, 1) # (B, 384, 9) -> (B, 9, 384)
        x = self.cnn(x).squeeze(-1)
        x = self.ffn(x)
        return (x,)

    def size(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class ResCNNVAE(nn.Module):
    def __init__(self, input_size=9, hidden_size=64, kernel_size=5, output_size=5, latent_dim=32):
        super().__init__()
        self.cnn = nn.Sequential(
            DownsampleBlock(input_size, hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            ResBlock(hidden_size, kernel_size),
            DownsampleBlock(hidden_size, hidden_size, kernel_size),
            nn.AdaptiveAvgPool1d(1),  # 64x1
        )
        # bottleneck
        self.fc_mu     = nn.Linear(hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(hidden_size, latent_dim)

        # decoder side
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, hidden_size//2),
            nn.ReLU(),
            nn.Linear(hidden_size//2, output_size)
        )

    def size(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu  # just use the mean at inference

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x).squeeze(-1)   # (B, 64)

        mu     = self.fc_mu(x)        # (B, latent_dim)
        logvar = self.fc_logvar(x)    # (B, latent_dim)
        z      = self.reparameterize(mu, logvar)  # (B, latent_dim)

        out = self.ffn(z)             # (B, output_size)
        return out, mu, logvar

# CUSTOM LOSS FOR ResCNNVAE
def ResCNNVAE_loss(beta=0.1):
    def _lossfn(logits, mu, logvar, labels):
        ce  = F.cross_entropy(logits, labels)
        kl  = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        return ce + beta * kl
    return _lossfn

class ResBlock(nn.Module):
    def __init__(self, hidden_size, kernel_size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size, padding=kernel_size//2), # HxT->HxT
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, padding=kernel_size//2), # HxT->HxT
            nn.BatchNorm1d(hidden_size)
        )
    def forward(self, x):
        out = self.block(x)
        out = out + x
        out = F.relu(out)
        return out

class DownsampleBlock(nn.Module):
    def __init__(self, in_size, out_size, kernel_size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_size, out_size, kernel_size, stride=2, padding=kernel_size//2), # HxT->HxT/2
            nn.BatchNorm1d(out_size),
            nn.ReLU(),
        )
    def forward(self, x):
        out = self.block(x)
        return out

# end region
# region RNNDynamics

# NEXT-STEP DYNAMICS MODELING WITH STAGE PREDICTION
class RNNDynamics(nn.Module):
    def __init__(self, model, input_size=64, hidden_size=64, output_size=64, freeze_stage_head=True):
        super().__init__()
        self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)

        self.old_stage_head = copy.deepcopy(model.ffn) # load the same feedforward network architecture and weights from the ResCNN model
        for p in self.old_stage_head.parameters(): # freeze the feedforward network weights so only the RNN learns
            p.requires_grad = not freeze_stage_head
        self.stage_head = nn.Sequential(
            nn.Linear(hidden_size, input_size),
            nn.ReLU(),
            self.old_stage_head
        ) # new stage prediction head that takes the RNN hidden state as input and outputs stage

        self.feature_head = nn.Sequential(
            nn.Linear(hidden_size, output_size),
            nn.ReLU(),
            nn.Linear(output_size, output_size),
            nn.ReLU(),
            nn.Linear(output_size, output_size)
        ) # new MLP to predict the next point in the feature space from the RNN

    def forward(self, x, h=None):
        out, h = self.rnn(x, h)
        x_pred = self.feature_head(out) # next CNN feature
        y_pred = self.stage_head(out) # next stage prediction from RNN hidden state
        return x_pred, y_pred, h

class ResDynamics(RNNDynamics):
    ## Essenitally the same as RNN dynamics except feature_head predicts x_{i+1}-x_i given x_i rather than x_{i+1} directly.
    def __init__(self, model, input_size=64, hidden_size=64, output_size=64, freeze_stage_head=True):
        super().__init__(model, input_size, hidden_size, output_size, freeze_stage_head)
        assert input_size==output_size, "ResDynamics requires input_size==output_size"

    def forward(self, x, h=None):
        out, h = self.rnn(x, h)
        x_pred = self.feature_head(out) + x # next CNN feature
        y_pred = self.stage_head(out) # next stage prediction from RNN hidden state
        return x_pred, y_pred, h

def RNNDynamics_loss(state_loss_weight=1.0, stage_loss_weight=1.0, ce_weight=None):
    def _lossfn(x_pred, y_pred, _, x_true, y_true):
        loss_dyn = F.mse_loss(x_pred, x_true)
        loss_stage = F.cross_entropy(
            y_pred.view(-1, y_pred.size(-1)), # flatten for cross-entropy. coming out of the RNN it'll be (B, L, F), we want (B*L, F)
            y_true.view(-1), # same here. _lossfn expects (B, L) and we need (B*L,) for cross-entropy
            weight=ce_weight # optional class weights for imbalanced stage classification (e.g. if some stages are much more common than others
        )
        loss = state_loss_weight * loss_dyn + stage_loss_weight * loss_stage # in practice, state_loss_w:stage_loss_w should be 8:1 to balance them out
        return loss
    return _lossfn
# end region
# region non-linear dynamics
# NLDynamics: MLP NEXT-STEP DYNAMICS MODELING
class NLDynamics(nn.Module):
    def __init__(self, input_size=64, hidden_size=128, output_size=None):
        r"""
        simple residual MLP to model nonlinear dynamics in a latent space,
        i.e. given x_t, predict x_{t+1} = f(x_t) + x_t
        """

        super().__init__()
        output_size = input_size
        self.resnet = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size)
        )
        nn.init.zeros_(self.resnet[-1].weight)
        nn.init.zeros_(self.resnet[-1].bias)


    def forward(self, x):
        return (self.resnet(x) + x,)


# region UMAP-related stuff

# ParametricUMAP: MLP to learn a parametric mapping from CNN feature space to UMAP space
class ParametricUMAP(nn.Module):
    def __init__(self, input_size=64, hidden_size=100, output_size=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
    def forward(self, x):
        return self.net(x)

