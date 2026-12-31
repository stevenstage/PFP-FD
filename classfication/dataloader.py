"""
dataloader.py
  * Pre-training : TDMS PMSM data (1.0 / 1.5 / 3.0 kW), labels unused.
  * Fine-tuning  : archive/Physical Motor Experiments/Motor_1..7, all signal channels,
                   class = fault level parsed from the file name (0 = healthy).
                   Windows of 512 (stride 30). A fixed test split is drawn first;
                   the fine-tune set (n_train labelled windows, class-balanced) is drawn
                   from the remaining windows, so the two sets never share a window.
"""
import os
import re
import glob
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from nptdms import TdmsFile

# data root: $PFP_DATA, else ./data next to this file (see README, 'Data')
DATA_ROOT = os.environ.get('PFP_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
ARCHIVE_ROOT = os.path.join(DATA_ROOT, 'archive', 'Physical Motor Experiments')
CACHE_ROOT = os.path.join(DATA_ROOT, 'pfp_cache')

WINDOW = 512
STRIDE = 30


class WindowDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


# ============================== TDMS (pre-training) ==============================
def get_tdms_files(directory):
    return sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.tdms')])


def read_tdms_file(filepath):
    tdms_file = TdmsFile.read(filepath)
    data_list = []

    # Extract data from all channels
    for group in tdms_file.groups():
        for channel in group.channels():
            data_list.append(channel[:])

    data = np.stack(data_list, axis=0)
    max_length = 12000000 if data.shape[0] == 3 else 3072000
    return data[:, :max_length]


def read_all_tdms_files(directory, start_label):
    data_list, label_list = [], []
    files = get_tdms_files(directory)
    
    if len(files) >= 2:
        data1 = read_tdms_file(files[0])
        data2 = read_tdms_file(files[1])
        combined_data = np.concatenate([data1, data2], axis=1)
        data_list.append(combined_data)
        label_list.append(start_label)
        
        for idx, file in enumerate(files[2:], start=1):
            data_list.append(read_tdms_file(file))
            label_list.append(start_label + idx)
    
    return data_list, label_list


def segment_tdms(data_list, label_list):
    segments, segment_labels = [], []
    
    for data, label in zip(data_list, label_list):
        window_size = 2000 if data.shape[0] == 3 else 512
        
        for i in range(0, data.shape[1] - window_size + 1, window_size):
            segments.append(data[:, i:i + window_size])
            segment_labels.append(label)
    
    segments = np.stack(segments, axis=0)
    segment_labels = np.stack(segment_labels, axis=0)
    
    idx = np.arange(len(segments))
    np.random.shuffle(idx)
    return segments[idx], segment_labels[idx]


def load_power_data(power_level, data_type='current', base_tdms_path=DATA_ROOT):
    if power_level.endswith('kW'):
        # Handle direct kW specification like '1.0kW'
        level_num = power_level[:-2]  # Remove 'kW'
        base_path = f'{base_tdms_path}/{power_level}/{data_type}/{data_type}'
    else:
        # Handle numeric specification like '1.0'
        level_num = power_level
        base_path = f'{base_tdms_path}/{power_level}kW/{data_type}/{data_type}'
    
    power_mapping = {'1.0': 0, '1.5': 15, '3.0': 30}
    start_label = power_mapping[level_num]
    return read_all_tdms_files(base_path, start_label=start_label)


def prepare_single_power_data(power_level, base_tdms_path=DATA_ROOT, train_ratio=0.8):
    """
    Prepare data from a single power level (for source or target dataset)
    """
    print(f"Processing power level: {power_level} from path: {base_tdms_path}")
    
    # Load and process data for the specified power level
    c_data, labels = load_power_data(power_level, 'current', base_tdms_path)
    c_data, labels = segment_tdms(c_data, labels)
    print(f"Current data shape: {c_data.shape}, Labels: {len(labels)}")
    
    v_data, _ = load_power_data(power_level, 'vibration', base_tdms_path)
    v_data, _ = segment_tdms(v_data, _)
    print(f"Vibration data shape: {v_data.shape}")
    
    # Downsample current data to match vibration resolution
    indices = np.linspace(0, 1999, 512).astype(int)
    c_data = c_data[:, :, indices]
    print(f"Downsampled current data shape: {c_data.shape}")
    
    # Combine current and vibration data
    combined_data = np.concatenate((c_data, v_data), axis=1)
    print(f"Combined data shape: {combined_data.shape}")
    
    # Shuffle data
    idx = np.arange(len(combined_data))
    np.random.shuffle(idx)
    combined_data, labels = combined_data[idx], labels[idx]
    
    # Convert to tensors
    combined_data = torch.tensor(combined_data, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)
    
    # Split into train, validation, and test sets
    total_size = len(combined_data)
    test_size = int(total_size * 0.01)
    remaining_size = total_size - test_size
    train_size = int(remaining_size * train_ratio)
    val_size = remaining_size - train_size
    
    print(f"Data split - Total: {total_size}, Train: {train_size}, Val: {val_size}, Test: {test_size}")
    
    # Get indices for splits
    indices = np.random.permutation(total_size)
    test_indices = indices[:test_size]
    train_indices = indices[test_size:test_size + train_size]
    val_indices = indices[test_size + train_size:]
    
    # Create datasets in official format
    train_dataset = {
        "samples": combined_data[train_indices],
        "labels": labels[train_indices]
    }
    
    val_dataset = {
        "samples": combined_data[val_indices],
        "labels": labels[val_indices]
    }
    
    test_dataset = {
        "samples": combined_data[test_indices],
        "labels": labels[test_indices]
    }
    
    return train_dataset, val_dataset, test_dataset


def clear_cache_if_params_changed(cache_path, current_params):
    meta_path = cache_path + "_meta.json"
    
    if not os.path.exists(meta_path):
        return False
    
    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        
        param_match = True
        for key, value in current_params.items():
            if key not in meta['params'] or meta['params'][key] != value:
                param_match = False
                break
        
        if not param_match:
            for ext in ['.pt', '_meta.json']:
                if os.path.exists(cache_path + ext):
                    os.remove(cache_path + ext)
            print(f"Cleared cache due to parameter change: {current_params} != {meta['params']}")
            return True
        return False
    
    except Exception as e:
        print(f"Error reading meta {e}")
        for ext in ['.pt', '_meta.json']:
            if os.path.exists(cache_path + ext):
                os.remove(cache_path + ext)
        return True


def save_with_metadata(cache_path, dataset, params):
    torch.save(dataset, cache_path + ".pt")
    
    meta = {
        'timestamp': datetime.now().isoformat(),
        'params': params
    }
    with open(cache_path + "_meta.json", 'w') as f:
        json.dump(meta, f, indent=2)


def combine_datasets(datasets):
    if not datasets:
        return None
    
    combined_samples = torch.cat([d['samples'] for d in datasets], dim=0)
    combined_labels = torch.cat([d['labels'] for d in datasets], dim=0)
    
    return {
        "samples": combined_samples,
        "labels": combined_labels
    }

def data_generator_pretraining_only(sourcedata_path, configs, force_rebuild=False):
    """All three TDMS power levels, every window used for self-supervised pre-training."""
    levels = ['1.0', '1.5', '3.0']
    cache_dir = os.path.join(sourcedata_path, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "pretraining_power_1.0_1.5_3.0_train_ratio_1.0000")
    params = {'power_levels': levels, 'train_ratio': 1, 'type': 'pretraining'}
    rebuild = force_rebuild or clear_cache_if_params_changed(cache_path, params)

    if rebuild or not os.path.exists(cache_path + ".pt"):
        parts = []
        for lv in levels:
            tr, _, _ = prepare_single_power_data(lv, sourcedata_path, train_ratio=1)
            parts.append(tr)
        ds = combine_datasets(parts)
        save_with_metadata(cache_path, {'train': ds}, params)
    else:
        print(f"Loading cached pre-training data from {cache_path}")
        ds = torch.load(cache_path + ".pt")['train']

    x = ds['samples'][:, :, :int(configs.TSlength_aligned)]
    loader = DataLoader(WindowDataset(x, ds['labels']), batch_size=configs.batch_size,
                        shuffle=True, drop_last=configs.drop_last, num_workers=0)
    print(f"Pre-training windows: {len(x)}  shape {tuple(x.shape)}")
    return loader


# ===================== Physical Motor Experiments (fine-tuning) =====================
MOTORS = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ARCHIVE_ROOT, 'Motor_*')))
TARGETS = MOTORS + ['Renomeado']

_FAULT_RE = re.compile(r'_([\d.]+)%?\.csv$')


def _fault_token(fname):
    m = _FAULT_RE.search(fname)
    return float(m.group(1)) if m else None


def load_motor_files(motor, force_rebuild=False):
    """Read every CSV of one motor -> list of (T, C) arrays, fault values, channel names."""
    os.makedirs(CACHE_ROOT, exist_ok=True)
    cache = os.path.join(CACHE_ROOT, f'{motor}_raw.npz')
    if os.path.exists(cache) and not force_rebuild:
        z = np.load(cache, allow_pickle=True)
        return list(z['arrays']), z['faults'], list(z['channels'])

    files = sorted(glob.glob(os.path.join(ARCHIVE_ROOT, motor, '*.csv')))
    arrays, faults, channels = [], [], None
    for f in files:
        fv = _fault_token(os.path.basename(f))
        if fv is None:
            print(f"  skip (no fault token): {os.path.basename(f)}")
            continue
        df = pd.read_csv(f)
        cols = [c for c in df.columns if c != 'time_seconds']
        if channels is None:
            channels = cols
        elif cols != channels:
            raise ValueError(f"{f}: channel layout differs from the rest of {motor}")
        arrays.append(df[cols].to_numpy(np.float32))
        faults.append(fv)
    faults = np.array(faults, dtype=np.float32)
    arr_obj = np.empty(len(arrays), dtype=object)
    arr_obj[:] = arrays
    np.savez(cache, arrays=arr_obj, faults=faults, channels=np.array(channels))
    print(f"{motor}: {len(arrays)} files, {len(channels)} channels -> cached {cache}")
    return arrays, faults, channels


# ------------------------------ Renomeado (IM, scope CSV) ------------------------------
RENOMEADO_DIR = os.path.join(DATA_ROOT, 'Renomeado')
RENOMEADO_WIN_PER_FILE = 20          # evenly spaced, non-overlapping 512-windows per 100k-sample file
_REN_RE = re.compile(r'^(\d+)_c\d+c\d+c\d+\.csv$')


def load_renomeado_windows(force_rebuild=False):
    """2619 Tektronix CSVs (CH1..CH4, 10 kHz, 100k samples). Label = leading integer (0..6).
    Returns X (N, 4, 512), y (N,), channel names."""
    os.makedirs(CACHE_ROOT, exist_ok=True)
    cache = os.path.join(CACHE_ROOT, f'Renomeado_w{RENOMEADO_WIN_PER_FILE}.npz')
    if os.path.exists(cache) and not force_rebuild:
        z = np.load(cache)
        X, y = z['X'], z['y']
        ok = np.isfinite(X).all(axis=(1, 2))
        return X[ok], y[ok], ['CH1', 'CH2', 'CH3', 'CH4']
    files = sorted(f for f in os.listdir(RENOMEADO_DIR) if _REN_RE.match(f))
    xs, ys = [], []
    for i, f in enumerate(files):
        path = os.path.join(RENOMEADO_DIR, f)
        with open(path) as fh:
            skip = next(j for j, line in enumerate(fh) if line.startswith('TIME'))
        df = pd.read_csv(path, skiprows=skip, usecols=['CH1', 'CH2', 'CH3', 'CH4'])
        a = df.apply(pd.to_numeric, errors='coerce').dropna().to_numpy(np.float32)
        starts = np.linspace(0, a.shape[0] - WINDOW, RENOMEADO_WIN_PER_FILE).astype(int)
        xs.append(np.stack([a[s:s + WINDOW].T for s in starts]))
        ys.append(np.full(len(starts), int(_REN_RE.match(f).group(1))))
        if i % 200 == 0:
            print(f"  Renomeado {i}/{len(files)}")
    X = np.concatenate(xs); y = np.concatenate(ys).astype(np.int64)
    ok = np.isfinite(X).all(axis=(1, 2))           # a few CH1 records contain 'inf' (scope overrange)
    if (~ok).any():
        print(f"  Renomeado: dropping {(~ok).sum()} windows with non-finite samples")
    X, y = X[ok], y[ok]
    np.savez(cache, X=X, y=y)
    print(f"Renomeado: {len(files)} files -> {X.shape} cached {cache}")
    return X, y, ['CH1', 'CH2', 'CH3', 'CH4']


def segment(arrays, labels, window=WINDOW, stride=STRIDE):
    xs, ys = [], []
    for a, y in zip(arrays, labels):
        for s in range(0, a.shape[0] - window + 1, stride):
            xs.append(a[s:s + window].T)          # (C, window)
            ys.append(y)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def segment_temporal(arrays, labels, test_frac=0.3, window=WINDOW, stride=STRIDE, test_stride=10):
    """Split every file in time: fine-tune pool = windows fully inside the first (1-test_frac) of the
    file, test = windows fully inside the last test_frac. No sample is shared between the two sets,
    and every operating point / fault level appears in both."""
    xp, yp, xt, yt = [], [], [], []
    for a, y in zip(arrays, labels):
        cut = int(a.shape[0] * (1 - test_frac))
        for s in range(0, cut - window + 1, stride):
            xp.append(a[s:s + window].T); yp.append(y)
        for s in range(cut, a.shape[0] - window + 1, test_stride):
            xt.append(a[s:s + window].T); yt.append(y)
    f = lambda v: np.stack(v).astype(np.float32)
    return f(xp), np.array(yp, dtype=np.int64), f(xt), np.array(yt, dtype=np.int64)


def zscore(X):
    """per window, per channel"""
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True)
    return ((X - mu) / (sd + 1e-6)).astype(np.float32)


_PHASE_I_RE = re.compile(r'(^|_)I[uvw]Act$|_[UVW]_phase_current')
CHANNEL_SETS = {
    # three phase currents + the drive's d/q currents (flux- and torque-producing current, % of rated)
    'cur_dq': lambda c: bool(_PHASE_I_RE.search(c)) or c.endswith(('FluxCurrentPct', 'TorqueCurrentPct')),
}


def select_channels(arrays, channels, name):
    """Keep only the channels of set `name` ('all' = no-op). Applied to the (T, C) file arrays before windowing,
    so window counts, the fine-tune draw and the test set are identical to the all-channel run."""
    if name == 'all':
        return arrays, channels
    idx = [i for i, c in enumerate(channels) if CHANNEL_SETS[name](c)]
    if len(idx) != 5:
        raise ValueError(f"channel set {name}: expected 5 channels, found {[channels[i] for i in idx]}")
    return [a[:, idx] for a in arrays], [channels[i] for i in idx]


def data_generator_motor(motor, configs, n_train, seed=2025, test_ratio=0.2, force_rebuild=False,
                         split='temporal', input_norm=0, channel_set='all'):
    """
    Returns (finetune_loader, test_loader, info).
    split='temporal' (default, Motor_*): each file split in time (first 70% -> fine-tune pool,
        last 30% -> test); fine-tune and test windows never share a sample.
    split='random' (old): random test_ratio of all windows; with stride 30 neighbouring windows
        overlap by 94%, so test windows overlap fine-tune windows (leaky) - kept for reference only.
    Renomeado: windows are already non-overlapping (20 per 100k-sample file) -> random split.
    The fine-tune set is n_train class-balanced windows drawn from the pool with `seed`;
    the test set does not depend on n_train or seed.
    input_norm=1: z-score every window per channel.
    input_norm=2: per-channel standardisation with mean/std of the fine-tuning set (keeps amplitude differences
        between windows; identical to baselines.py --std 1).
    """
    if motor == 'Renomeado':
        if channel_set != 'all':
            raise ValueError('Renomeado CH1..CH4 = 3 phase currents + flux (per user) -> already a current-type set, use channel_set=all')
        X, y, channels = load_renomeado_windows(force_rebuild)
        levels = np.unique(y).astype(float)
        rng = np.random.RandomState(2025)
        perm = rng.permutation(len(y)); n_test = int(len(y) * test_ratio)
        Xt, yt, Xp, yp = X[perm[:n_test]], y[perm[:n_test]], X[perm[n_test:]], y[perm[n_test:]]
        split = 'random(non-overlapping windows)'
    else:
        arrays, faults, channels = load_motor_files(motor, force_rebuild)
        arrays, channels = select_channels(arrays, channels, channel_set)
        levels = np.unique(faults)
        labels = np.searchsorted(levels, faults)
        if split == 'temporal':
            Xp, yp, Xt, yt = segment_temporal(arrays, labels)
        else:
            X, y = segment(arrays, labels)
            rng = np.random.RandomState(2025)
            perm = rng.permutation(len(y)); n_test = int(len(y) * test_ratio)
            Xt, yt, Xp, yp = X[perm[:n_test]], y[perm[:n_test]], X[perm[n_test:]], y[perm[n_test:]]

    n_cls = len(levels)
    per_cls = n_train // n_cls
    rng_ft = np.random.RandomState(seed)
    ft_idx = []
    for c in range(n_cls):
        cand = np.where(yp == c)[0]
        if len(cand) < per_cls:
            raise ValueError(f"{motor}: class {c} has only {len(cand)} pool windows, need {per_cls}")
        ft_idx.append(rng_ft.choice(cand, per_cls, replace=False))
    ft_idx = np.concatenate(ft_idx)
    Xf, yf = Xp[ft_idx], yp[ft_idx]
    if input_norm == 1:
        Xf, Xt = zscore(Xf), zscore(Xt)
    elif input_norm == 2:   # Q7 arm 1: same scaling as baselines.py --std 1 (fine-tune-set stats per channel)
        mu = Xf.mean(axis=(0, 2), keepdims=True); sd = Xf.std(axis=(0, 2), keepdims=True) + 1e-6
        Xf, Xt = ((Xf - mu) / sd).astype(np.float32), ((Xt - mu) / sd).astype(np.float32)

    info = {'motor': motor, 'split': split, 'input_norm': int(input_norm), 'channels': list(channels),
            'n_channels': len(channels), 'fault_levels': [float(v) for v in levels], 'n_classes': n_cls,
            'n_pool': int(len(yp)), 'n_finetune': int(len(yf)), 'n_test': int(len(yt))}
    print(json.dumps(info, indent=1))

    bs = min(configs.target_batch_size, len(yf))
    ft_loader = DataLoader(WindowDataset(Xf, yf), batch_size=bs, shuffle=True, drop_last=False, num_workers=0)
    # the encoder processes batch x n_channels sequences at once -> cap that product (12-channel motors OOM at 256)
    test_bs = max(8, 512 // len(channels))
    test_loader = DataLoader(WindowDataset(Xt, yt), batch_size=test_bs, shuffle=False, drop_last=False, num_workers=0)
    return ft_loader, test_loader, info
