# PFP-FD Classification

Cross-motor fault-severity classification for permanent-magnet and induction motors.
The released pipeline uses self-supervised pre-training on PMSM TDMS data followed by few-label fine-tuning on target-motor measurements.

## Final method

The final configuration is defined in `jobs/finetune.txt`:

- 512-sample input windows
- three phase currents plus `FluxCurrentPct` and `TorqueCurrentPct` (`--channels cur_dq`)
- scale-invariant frequency-domain knowledge-base layer (`--kb_mode free --kb_scale_inv 1`)
- channel-independent convolutional encoder with global-average pooling (`--enc_pool gap`)
- early cross-channel multi-head attention (`--ch_mix 1`)
- SE-style channel aggregation
- full fine-tuning from the Q11 fixed hard-negative pre-trained checkpoint
- AdamW-style fine-tuning recipe with cosine schedules (`--recipe bl2`)
- temporal per-file split: the fine-tuning pool and test windows do not overlap

## Repository layout

```text
main.py                  Training entry point
model.py                 Knowledge-base layer, encoder, channel mixing, LoRA, losses
trainer.py               Pre-training and fine-tuning loops, evaluation, metrics
dataloader.py            TDMS and target-motor loaders, windowing, temporal split
loss.py                  Automatic multi-task loss weighting
baselines.py             MiniRocket, TSPerceiver, XCM, TSSequencer, PatchTST, Mantis

config_files/
└── Koera_Configs.py     Default model and training configuration

utils/
├── augmentations.py
├── masking.py
├── tools.py
└── utils.py

jobs/
├── pretrain.txt         Final pre-training command
├── finetune.txt         Final model runs
└── baselines.txt        Baseline runs

run_jobs.sh              Resumable launcher for main.py
run_baselines.sh         Resumable launcher for baselines.py
requirements.txt         Python dependencies
```

## Installation

Tested with Python 3.12 and CUDA 12.1.

```bash
pip install -r requirements.txt
```

For CPU-only use, install the appropriate PyTorch build for the local environment.

## Data layout

By default, data is read from `./data` and experiment outputs are written to `./runs`.
The locations can be changed with `PFP_DATA` and `PFP_RUNS`:

```bash
export PFP_DATA=/path/to/data
export PFP_RUNS=/path/to/runs
```

Expected directory structure:

```text
data/
├── 1.0kW/
│   ├── current/current/*.tdms
│   └── vibration/vibration/*.tdms
├── 1.5kW/
│   ├── current/current/*.tdms
│   └── vibration/vibration/*.tdms
├── 3.0kW/
│   ├── current/current/*.tdms
│   └── vibration/vibration/*.tdms
├── archive/
│   └── Physical Motor Experiments/
│       ├── Motor_1_370W_IM/*.csv
│       ├── Motor_2_370W_PMSM/*.csv
│       └── ...
└── Renomeado/*.csv
```

The target-motor CSV files must contain a `time_seconds` column and signal columns.
Fault severity is parsed from the final numeric token in each filename. `Renomeado` files use the leading integer as the class label.
Window caches are created automatically under `data/pfp_cache/` and are not part of the repository.

## Reproduce the main experiments

Run these commands from the repository root:

```bash
# 1. Self-supervised pre-training
./run_jobs.sh jobs/pretrain.txt 1

# 2. Final model: full fine-tuning and LoRA runs
./run_jobs.sh jobs/finetune.txt 3

# 3. Baselines
./run_baselines.sh jobs/baselines.txt 1
```

The launchers accept a second argument specifying the number of concurrent workers.
They create lock directories under `$PFP_RUNS` so interrupted jobs can be resumed safely.
Completed jobs are skipped on the next invocation; remove the corresponding lock directory to rerun a job.

The pre-training command creates the checkpoint used by `jobs/finetune.txt`:

```text
$PFP_RUNS/step2/pre_train_free_si1_seed2025_ep20_negfix/
saved_models/ckp_ep20.pt
```

A single fine-tuning run can be started directly, for example:

```bash
python main.py \
  --training_mode fine_tune \
  --motor Motor_3_7500W_PMSM \
  --n_train 480 \
  --channels cur_dq \
  --kb_mode free \
  --kb_scale_inv 1 \
  --clf_kb 1 \
  --enc_pool gap \
  --ch_mix 1 \
  --recipe bl2 \
  --lr 5e-4 \
  --init pretrained \
  --use_pretrain_epoch_dir \
    step2/pre_train_free_si1_seed2025_ep20_negfix/saved_models/ckp_ep20.pt
```

## Evaluation protocol

For each target motor:

1. Each CSV file is split temporally.
2. The first 70% of each file forms the fine-tuning pool.
3. The final 30% forms the fixed test set.
4. Labelled fine-tuning windows are sampled class-balanced from the pool.
5. Fine-tuning budgets are `n = 120, 240, 480, 960`.
6. Seeds are `2025`, `1`, and `2`.

The test set is independent of the fine-tuning budget and seed. The default reports in the logs include accuracy, macro precision, macro recall, macro F1, and auxiliary metrics.

## Baselines

`baselines.py` uses the same target-motor loader, temporal split, class-balanced sampling, and test windows as the main model.
The available models are:

```text
minirocket
patchtst
tssequencer
tsperceiver
xcm
mantis
```

The first five models are provided by `tsai`. `mantis` uses the Mantis-8M model from Hugging Face and downloads its weights automatically unless `MANTIS_PATH` points to a local model directory.
