"""Unsupervised baselines for the per-asset density protocol.

Each model here exposes the two methods the protocol already calls -- forward()
for the healthy-only adaptation stage and encode() for scoring -- so a baseline
drops in where FAT goes with the loader, the Ledoit-Wolf head, the c-index and
the operating-plane coverage all held fixed.  That is the entire point: the only
thing that varies between rows of the benchmark is the feature extractor, so a
difference between rows cannot be a difference in protocol.

Supervised versions of most of these exist and are what the literature reports,
but they read the severity label, and a label does not exist before the fault
does.  Scoring them beside FAT would answer a different question -- how much
labels are worth -- and would flatter them for information the deployed system
never has.  So every baseline here is fitted on healthy windows only.

Two families:

  learned   cnn / lstm / transformer / moment.  A bottleneck autoencoder over
            ONE motor's healthy windows, which is the same stage, the same data
            and the same epoch budget FAT's adapt gets.  The bottleneck is what
            makes the objective non-trivial: encode() returns a d_model code per
            channel, from which the decoder has to rebuild all seq_len samples,
            so the identity shortcut a sequence-to-sequence autoencoder would
            otherwise find is closed off.

  fixed     stats / orderbin.  No parameters at all, so there is nothing to
            adapt and the row measures the preprocessing plus the density head
            alone.  These are the ones that actually have to be beaten: a
            16-number readout that needs no GPU and no training is what a drive
            can compute in its own idle cycles, so an encoder has to earn its
            place against that rather than against a random projection.

Channel handling matches FAT exactly -- channel-independent, per-channel codes
concatenated -- so the learned baselines hand the density head a feature vector
of the same 8*d_model width FAT does.  Anything wider (MOMENT is 768 per
channel) has to be reduced with --feat_pca or the head is estimating a
covariance with far more dimensions than it has healthy windows.
"""

import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# learned: bottleneck autoencoders
# --------------------------------------------------------------------------

class _ConvEncoder(nn.Module):
    """Strided 1-D conv stack, one channel in, d_model out.

    Four stride-4 blocks take seq_len 512 down to 2 positions, which encode()
    then averages.  Kernel 7 at the first layer spans 3.5 ms at 2 kHz; under
    order resampling that is a fixed fraction of an electrical cycle at any
    speed, which is the property the arm exists to provide.
    """

    def __init__(self, d_model):
        super().__init__()
        c = d_model
        self.net = nn.Sequential(
            nn.Conv1d(1, c // 2, 7, stride=4, padding=3), nn.GELU(),
            nn.Conv1d(c // 2, c, 5, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(c, c, 5, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(c, c, 3, stride=4, padding=1), nn.GELU(),
        )

    def forward(self, x):                      # [n, 1, L] -> [n, L', d_model]
        return self.net(x).transpose(1, 2)


class _LSTMEncoder(nn.Module):
    """Patch the series, then one LSTM over the patches.

    Patching rather than per-sample stepping is not a nicety: 512 sequential
    steps at 2 kHz backpropagates through a 512-deep graph and the gradient is
    gone long before it reaches the start of the window.  patch_len 16 leaves 32
    steps, which is what the myenv baseline does too (trad.py patches before its
    LSTM for the same reason).
    """

    def __init__(self, d_model, patch_len=16, layers=2):
        super().__init__()
        self.patch_len = patch_len
        self.net = nn.LSTM(patch_len, d_model, layers, batch_first=True, dropout=0.1)

    def forward(self, x):                      # [n, 1, L] -> [n, L/patch, d_model]
        n, _, L = x.shape
        x = x.reshape(n, L // self.patch_len, self.patch_len)
        out, _ = self.net(x)
        return out


class _TransformerEncoder(nn.Module):
    """Patch embedding + learned positions + a plain pre-norm encoder stack.

    Deliberately the textbook article rather than anything frequency-aware: the
    whole reason this row is in the table is to say what a generic transformer
    of the same width and depth as FAT's gets on the same data, so its only
    differences from FAT should be the ones FAT claims as contributions.
    """

    def __init__(self, d_model, n_heads, d_ff, layers, seq_len, patch_len=16, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        n_patch = seq_len // patch_len
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patch, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=dropout,
                                           batch_first=True, norm_first=True,
                                           activation='gelu')
        self.net = nn.TransformerEncoder(layer, layers)

    def forward(self, x):                      # [n, 1, L] -> [n, n_patch, d_model]
        n, _, L = x.shape
        x = x.reshape(n, L // self.patch_len, self.patch_len)
        return self.net(self.proj(x) + self.pos)


class _Decoder(nn.Module):
    """Pooled code -> the whole window.  Used for training only.

    Named so that no key contains "encoder", because the adapt stage saves
    exactly the tensors whose key matches 'encoder' or 'enc_embedding' and the
    decoder is not on the scoring path.  Keeping it out of the checkpoint is
    also what lets a baseline checkpoint stay the same size as FAT's.
    """

    def __init__(self, d_model, seq_len, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(),
                                 nn.Linear(hidden, seq_len))

    def forward(self, z):                      # [n, d_model] -> [n, L]
        return self.net(z)


# --------------------------------------------------------------------------
# fixed: no parameters
# --------------------------------------------------------------------------

def _stats_features(x):
    """Classical condition-monitoring statistics, per channel.

    The eight that every vibration/current textbook lists, and the reason the
    row is worth having: kurtosis and crest factor are the standard incipient
    fault indicators, so this is not a straw man but the method the baseline
    system in the field would actually be running.
    """
    eps = 1e-8
    mu = x.mean(dim=1)
    sd = x.std(dim=1)
    rms = x.pow(2).mean(dim=1).sqrt()
    peak = x.abs().amax(dim=1)
    z = (x - mu.unsqueeze(1)) / (sd.unsqueeze(1) + eps)
    return torch.stack([
        mu, sd, rms,
        z.pow(4).mean(dim=1),                                  # kurtosis
        z.pow(3).mean(dim=1),                                  # skewness
        peak / (rms + eps),                                    # crest factor
        peak - x.amin(dim=1),                                  # peak-to-peak
        rms / (x.abs().mean(dim=1) + eps),                     # shape factor
    ], dim=-1)


def _orderbin_features(x, n_cyc):
    """Log magnitude at the first two order bins, per channel.

    Order resampling puts electrical order m on rFFT bin m*n_cyc exactly, at
    every speed -- that is what the resampling buys -- so orders 1 and 2 are
    bins n_cyc and 2*n_cyc and need no peak search.  Two choices worth stating:

    LOG magnitude, because the discriminative quantity found on this data is the
    RATIO between the two bins, and a ratio is a difference of logs.  The density
    head is linear in its features, so handing it logs is what puts a ratio
    inside its reach; handing it raw magnitudes does not.

    Magnitude only, no cross-channel phase.  Phase was measured on these motors
    and did not help, so carrying it would add 8 dimensions of noise to a head
    that is already estimating a covariance from ~1000 windows.
    """
    Xf = torch.fft.rfft(x, dim=1)
    bins = [n_cyc, 2 * n_cyc]
    mag = Xf[:, bins, :].abs()                         # [n, 2, C]
    return torch.log(mag + 1e-8).permute(0, 2, 1)      # [n, C, 2]


# --------------------------------------------------------------------------
# MOMENT
# --------------------------------------------------------------------------

def _load_moment(configs):
    """Build MOMENT from the local HuggingFace cache, weights and all.

    Constructed rather than fetched through from_pretrained(): the momentfm in
    myenv predates the huggingface_hub that is installed next to it, and the
    hub mixin now calls the class without the positional `config` its __init__
    still requires.  Reading config.json and the safetensors directly sidesteps
    that and needs no network, which also means the benchmark does not silently
    change if the Hub does.

    The T5 backbone is built from the t5_config embedded in MOMENT's own
    config.json, so google/flan-t5-base is never downloaded -- every weight
    comes out of MOMENT's checkpoint.
    """
    from safetensors.torch import load_file

    home = os.environ.get('MOMENT_HOME', 'MOMENT')
    if home not in sys.path:
        sys.path.insert(0, home)
    from momentfm.models.moment import MOMENTPipeline

    hub = os.environ.get('HF_HUB_CACHE',
                         os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache')), 'huggingface', 'hub'))
    size = getattr(configs, 'moment_size', 'base')
    snaps = sorted(glob.glob(os.path.join(hub, f'models--AutonLab--MOMENT-1-{size}', 'snapshots', '*')))
    if not snaps:
        raise FileNotFoundError(
            f'no cached MOMENT-1-{size} under {hub}. Set HF_HOME/HF_HUB_CACHE, '
            f'or fetch it once with HF_ENDPOINT=https://hf-mirror.com')
    snap = snaps[-1]

    cfg = json.load(open(os.path.join(snap, 'config.json')))
    model = MOMENTPipeline(config=cfg, model_kwargs={
        'task_name': 'reconstruction',        # the only pre-trained head; embed() ignores it
        'mask_ratio': configs.mask_rate,
        'freeze_encoder': False,
        'freeze_embedder': False,
    })
    model.init()
    missing, _ = model.load_state_dict(load_file(os.path.join(snap, 'model.safetensors')),
                                       strict=False)
    if missing:
        raise RuntimeError(f'MOMENT checkpoint is missing {len(missing)} tensors, '
                           f'e.g. {missing[:3]} -- refusing to score a half-loaded encoder')
    return model


class _Moment(nn.Module):
    """MOMENT wrapper whose every parameter is saved by the adapt stage.

    The attribute is called `encoder` for a mechanical reason: the adapt stage
    keeps the tensors whose key contains 'encoder', and MOMENT needs its
    patch_embedding as well as its transformer at scoring time.  Nesting the
    whole pipeline under `encoder.` makes every key match, so nothing needed by
    embed() is dropped on the way to disk.
    """

    def __init__(self, configs):
        super().__init__()
        self.encoder = _load_moment(configs)
        self.d_out = self.encoder.config.d_model

    def _flat(self, x):
        bs, seq_len, n_vars = x.shape
        return x.permute(0, 2, 1).reshape(bs * n_vars, 1, seq_len), bs, n_vars

    def recon_loss(self, x):
        xf, _, _ = self._flat(x)
        mask_in = torch.ones(xf.shape[0], xf.shape[-1], device=xf.device)
        out = self.encoder(x_enc=xf, input_mask=mask_in)
        # score only the positions MOMENT actually hid: the unmasked ones are
        # copied through, so including them would dilute the objective with
        # samples the model was handed for free
        m = out.pretrain_mask.unsqueeze(1) if out.pretrain_mask.dim() == 2 else out.pretrain_mask
        hidden = (1.0 - m.float())
        se = (out.reconstruction - xf).pow(2) * hidden
        return se.sum() / hidden.sum().clamp(min=1.0)

    def encode(self, x, pool='mean'):
        xf, bs, n_vars = self._flat(x)
        mask_in = torch.ones(xf.shape[0], xf.shape[-1], device=xf.device)
        z = self.encoder.embed(x_enc=xf, input_mask=mask_in, reduction='mean').embeddings
        return z.reshape(bs, n_vars * self.d_out)


# --------------------------------------------------------------------------

LEARNED = ('cnn', 'lstm', 'transformer', 'moment')
FIXED = ('stats', 'orderbin')


class Model(nn.Module):
    """One module for every baseline, selected by --baseline.

    The forward() signature is the seven-tuple the adapt loop unpacks, with the
    contrastive slot returning a constant zero: these baselines reconstruct and
    nothing else, so there is no second term to weight.  That keeps the printed
    loss columns and the best-checkpoint selection working untouched -- the
    reconstruction number lands in the same column FAT's does, and --pt_select
    means the same thing for both.
    """

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.kind = getattr(configs, 'baseline', 'cnn')
        seq_len, d_model = configs.seq_len, configs.d_model

        if self.kind == 'moment':
            self.encoder = _Moment(configs)
            self.dim_per_channel = self.encoder.d_out
        elif self.kind in LEARNED:
            if self.kind == 'cnn':
                self.encoder = _ConvEncoder(d_model)
            elif self.kind == 'lstm':
                self.encoder = _LSTMEncoder(d_model)
            else:
                self.encoder = _TransformerEncoder(d_model, configs.n_heads, configs.d_ff,
                                                   configs.e_layers, seq_len,
                                                   dropout=configs.dropout)
            self.decoder = _Decoder(d_model, seq_len)
            self.dim_per_channel = d_model
        elif self.kind in FIXED:
            # No parameters, but _select_optimizer would choke on an empty
            # parameter list if anyone did run the adapt stage, and the param
            # count print would read 0 and look like a bug.  One unused scalar
            # keeps both honest; the script skips adaptation for these anyway.
            self.register_parameter('unused', nn.Parameter(torch.zeros(1)))
            self.dim_per_channel = 8 if self.kind == 'stats' else 2
        else:
            raise ValueError(f'unknown --baseline {self.kind} '
                             f'(choose from {LEARNED + FIXED})')

    # -- adapt stage --------------------------------------------------------

    def _recon_loss(self, x):
        bs, seq_len, n_vars = x.shape
        xf = x.permute(0, 2, 1).reshape(bs * n_vars, 1, seq_len)
        z = self.encoder(xf).mean(dim=1)               # the bottleneck
        return nn.functional.mse_loss(self.decoder(z), xf.squeeze(1))

    def forward(self, batch_x):
        zero = torch.zeros((), device=batch_x.device)
        if self.kind in FIXED:
            # nothing to fit; returning a constant keeps the loop harmless if
            # it is ever pointed at one of these by mistake
            return zero, zero, zero, None, None, None, None
        loss = self.encoder.recon_loss(batch_x) if self.kind == 'moment' \
            else self._recon_loss(batch_x)
        return loss, zero, loss, None, None, None, None

    # -- scoring stage ------------------------------------------------------

    def encode(self, batch_x, pool='mean'):
        """[bs, seq_len, n_vars] -> [bs, n_vars * dim_per_channel]."""
        if self.kind == 'stats':
            f = _stats_features(batch_x)
        elif self.kind == 'orderbin':
            f = _orderbin_features(batch_x, self.configs.archive_n_cyc)
        elif self.kind == 'moment':
            return self.encoder.encode(batch_x, pool)
        else:
            bs, seq_len, n_vars = batch_x.shape
            xf = batch_x.permute(0, 2, 1).reshape(bs * n_vars, 1, seq_len)
            h = self.encoder(xf)                        # [bs*n_vars, L', d]
            if pool == 'mean':
                z = h.mean(dim=1)
            elif pool == 'last':
                z = h[:, -1, :]
            elif pool == 'meanstd':
                z = torch.cat([h.mean(dim=1), h.std(dim=1)], dim=-1)
            else:
                raise ValueError(f'unknown pool: {pool}')
            return z.reshape(bs, -1)
        return f.reshape(batch_x.shape[0], -1)          # fixed: [bs, C, k] -> [bs, C*k]
