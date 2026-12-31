"""
baselines.py - supervised and foundation-model baselines under the SAME protocol as main.py.

Every baseline sees exactly the windows of the PFP-FD run with the same (--motor, --n_train, --seed, --channels):
data_generator_motor() draws the class-balanced fine-tuning set from the per-file temporal pool and returns the
fixed temporal test split. Training runs a fixed number of epochs and the LAST-epoch test accuracy is reported
(no test-set model selection), like main.py.

Models
  patchtst | tssequencer | tsperceiver | xcm | minirocket : trained from scratch (architectures from the tsai library)
  mantis                                                    : Mantis-8M (paris-noah/Mantis-8M), fine-tuned

Input scaling for the from-scratch models: per-channel standardisation with mean/std of the fine-tuning set
(--std 1, default). The drive channels differ by up to ~1000x in amplitude, and these architectures have no
amplitude-equivariant front end; without it they would be handicapped by a choice that is not theirs.
Mantis applies its own per-window instance normalisation.

The output line parsed by summarize.py --baselines is
  RESULT model=<m> motor=<motor> n=<n> seed=<s> channels=<c> acc=<acc> f1=<f1>

Examples
  python baselines.py --model patchtst --motor Motor_3_7500W_PMSM --channels cur_dq --seed 2025
  python baselines.py --model mantis   --motor Renomeado --seed 1
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataloader import data_generator_motor, TARGETS

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True,
                choices=['patchtst', 'tssequencer', 'tsperceiver', 'xcm', 'minirocket', 'mantis'])
ap.add_argument('--motor', default='Motor_3_7500W_PMSM', help=f'one of {TARGETS}')
ap.add_argument('--n_train', default=480, type=int)
ap.add_argument('--seed', default=2025, type=int)
ap.add_argument('--channels', default='all', choices=['all', 'cur_dq'])
ap.add_argument('--epochs', default=None, type=int, help='default: 500 (from scratch), 100 (mantis)')
ap.add_argument('--lr', default=None, type=float, help='default: 5e-4 (from scratch), 2e-4 (mantis)')
ap.add_argument('--batch_size', default=32, type=int)
ap.add_argument('--hidden', default=64, type=int)
ap.add_argument('--layers', default=3, type=int)
ap.add_argument('--std', default=1, type=int, help='1: per-channel standardisation with fine-tuning-set stats')
ap.add_argument('--device', default='cuda')
ap.add_argument('--mantis_path', default=os.environ.get('MANTIS_PATH', 'paris-noah/Mantis-8M'),
                help='HF repo id or local dir with config.json + model.safetensors')
ap.add_argument('--mantis_bs', default=256, type=int, help='Mantis fine-tuning batch size (MantisTrainer default 256)')
ap.add_argument('--out_dir', default=os.environ.get('PFP_RUNS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')) + '/baselines')
a = ap.parse_args()
if a.epochs is None:
    a.epochs = 100 if a.model == 'mantis' else 500
if a.lr is None:
    a.lr = 2e-4 if a.model == 'mantis' else 5e-4


class _Cfg:                                   # data_generator_motor only reads these two fields
    target_batch_size = a.batch_size
    TSlength_aligned = 512


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def tensors(dl):
    xs, ys = zip(*[(x, y) for x, y in dl])
    return torch.cat(xs).float(), torch.cat(ys).long()


def build_scratch(name, c_in, n_cls, L):
    """Architectures from the tsai library (https://github.com/timeseriesAI/tsai), default settings except width/depth."""
    if name == 'patchtst':
        from tsai.models.PatchTST import PatchTST            # forecaster: output [bs, c_in, pred_dim]
        return _PatchTSTCls(PatchTST(c_in=c_in, c_out=c_in, seq_len=L, pred_dim=n_cls, n_layers=a.layers,
                                     d_model=a.hidden, n_heads=8, d_ff=2 * a.hidden, patch_len=16, stride=8))
    if name == 'tssequencer':
        from tsai.models.TSSequencerPlus import TSSequencerPlus
        return TSSequencerPlus(c_in, n_cls, L, d_model=a.hidden, depth=a.layers, token_size=16, dropout=0.1)
    if name == 'tsperceiver':
        from tsai.models.TSPerceiver import TSPerceiver
        return TSPerceiver(c_in, n_cls, L, n_latents=128, d_latent=a.hidden, n_layers=a.layers)
    if name == 'xcm':
        from tsai.models.XCMPlus import XCMPlus
        return XCMPlus(c_in, n_cls, L, nf=a.hidden)
    if name == 'minirocket':
        from tsai.models.MINIROCKETPlus_Pytorch import MiniRocketPlus
        return MiniRocketPlus(c_in, n_cls, L)
    raise ValueError(name)


class _PatchTSTCls(nn.Module):
    """tsai's PatchTST is a channel-independent forecaster with output [bs, c_in, pred_dim] (c_out is ignored).
    For classification the shared head predicts pred_dim = n_classes logits per channel; they are averaged over
    channels (channel-independent design, same aggregation principle as PFP-FD)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).mean(1)


def run_scratch(Xf, yf, Xt, yt, n_cls, dev):
    if a.std:
        mu = Xf.mean(dim=(0, 2), keepdim=True); sd = Xf.std(dim=(0, 2), keepdim=True) + 1e-6
        Xf, Xt = (Xf - mu) / sd, (Xt - mu) / sd
    model = build_scratch(a.model, Xf.shape[1], n_cls, Xf.shape[2]).to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(yf) / a.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(yf), generator=g)
        for i in range(0, len(yf), a.batch_size):
            idx = perm[i:i + a.batch_size]
            x, y = Xf[idx].to(dev), yf[idx].to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
        if ep % 50 == 0 or ep == a.epochs:
            pred = predict(model, Xt, dev)
            print(f'ep{ep}: loss={loss.item():.4f} test_acc={100 * (pred == yt.numpy()).mean():.4f}', flush=True)
    return pred, n_par


@torch.no_grad()
def predict(model, X, dev, bs=256):
    model.eval()
    return np.concatenate([model(X[i:i + bs].to(dev)).argmax(1).cpu().numpy() for i in range(0, len(X), bs)])


def run_mantis(Xf, yf, Xt, yt, n_cls, dev):
    """Mantis-8M, full fine-tuning (as in the Mantis paper's fine-tuning setting). Channels are encoded independently
    by the univariate backbone and the embeddings are concatenated by MantisTrainer (no channel projector)."""
    # mantis.trainer imports datasets.arrow_dataset.Dataset only for a type check in pretrain(); in this env
    # pyarrow 26 needs NumPy 2 and fails to import. Stub the module so fit()/predict() (unchanged) can load.
    # The stub exists only while mantis.trainer is imported (transformers probes `datasets` via find_spec, so it
    # is imported first and the stub is removed afterwards).
    import sys, types
    import transformers  # noqa: F401
    from mantis.architecture import Mantis8M
    stub = types.ModuleType('datasets.arrow_dataset'); stub.Dataset = type('Dataset', (), {})
    pkg = types.ModuleType('datasets'); pkg.arrow_dataset = stub
    sys.modules['datasets'], sys.modules['datasets.arrow_dataset'] = pkg, stub
    try:
        from mantis.trainer import MantisTrainer
    finally:
        sys.modules.pop('datasets', None); sys.modules.pop('datasets.arrow_dataset', None)
    net = Mantis8M(device=dev).from_pretrained(a.mantis_path)
    model = MantisTrainer(device=dev, network=net)
    n_par = sum(p.numel() for p in net.parameters())

    def init_optimizer(params):
        return torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.1)

    model.fit(Xf.numpy(), yf.numpy(), num_epochs=a.epochs, fine_tuning_type='full', init_optimizer=init_optimizer,
              batch_size=a.mantis_bs)
    pred = model.predict(Xt.numpy(), batch_size=a.mantis_bs)
    pred = pred.cpu().numpy() if torch.is_tensor(pred) else np.asarray(pred)
    return pred, n_par


def main():
    set_seed(a.seed)
    dev = torch.device(a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    ft_dl, te_dl, info = data_generator_motor(a.motor, _Cfg, a.n_train, seed=a.seed, split='temporal',
                                              input_norm=0, channel_set=a.channels)
    Xf, yf = tensors(ft_dl); Xt, yt = tensors(te_dl)
    n_cls = info['n_classes']
    t0 = time.time()
    pred, n_par = (run_mantis if a.model == 'mantis' else run_scratch)(Xf, yf, Xt, yt, n_cls, dev)
    acc = 100 * (pred == yt.numpy()).mean()
    f1 = 100 * f1_score(yt.numpy(), pred, average='macro')
    res = dict(model=a.model, motor=a.motor, n=a.n_train, seed=a.seed, channels=a.channels, acc=round(acc, 4),
               f1=round(f1, 4), params=int(n_par), train_s=round(time.time() - t0, 1), epochs=a.epochs, lr=a.lr,
               std=a.std, n_channels=info['n_channels'], n_test=info['n_test'])
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f'{a.model}_{a.motor}_n{a.n_train}_{a.channels}_seed{a.seed}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print('RESULT ' + ' '.join(f'{k}={res[k]}' for k in ('model', 'motor', 'n', 'seed', 'channels', 'acc', 'f1')))


if __name__ == '__main__':
    main()
