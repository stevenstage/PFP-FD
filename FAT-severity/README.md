# FAT-severity: per-asset winding-fault severity scoring with a pre-trained FAT encoder

Takes a pre-trained FAT encoder and, for each motor separately:

1. **Preprocessing**: slices 2 kHz drive telemetry into windows, with optional angular (order) resampling and common-cause normalisation.
2. **Healthy-only adaptation**: continues self-supervised training on **that motor's healthy recordings only**.
3. **Testing**: fits a density model (flow / Mahalanobis) on the healthy windows, scores the fault windows, and reports how well the score ranks fault severity.

No fault labels are used for training. Severity labels are only read at evaluation time.

Built on the official FAT implementation (KDD'25). See [`README_upstream_FAT.md`](README_upstream_FAT.md) and the citation below.

## Install

```bash
pip install -r requirements.txt     # Python 3.10, PyTorch >= 2.4, CUDA GPU recommended
```

## Data

Put the motor winding-fault dataset here:

```
data/archive/
├── HIL Experiments/HIL_<power>W/Motor_<i>_.../*.csv
└── Physical Motor Experiments/Motor_<i>_<power>W_<type>/*.csv
```

Each CSV holds 1–2 s of telemetry at 2 kHz. Fault severity, frequency and load are parsed from the file name.
To keep the data somewhere else, set `FAT_DATA_ROOT=/path/to/parent` (the parent of `archive/`).

## Pre-trained encoder

`checkpoints/fat_tdms_pretrained.pth` (0.73 M parameters, ~3 MB) ships with the repo and is used by default.
To use your own, set `FAT_CKPT=/path/to/ckpt.pth`.

## Run

```bash
# Physical motors, full pipeline (adapt + score + summary)
ARM=order5 bash scripts/pm_per_asset.sh

# HIL rigs
GROUP=HIL ARM=order5 bash scripts/pm_per_asset.sh
```

Outputs are written to `outputs/` (checkpoints, per-motor CSVs, logs, summary tables). A full sweep can reach tens of GB, so `FAT_CACHE_ROOT=/big/disk` moves them elsewhere.

### Main options (environment variables)

| Variable | Values | Meaning |
|---|---|---|
| `GROUP` | `PM` (default), `HIL` | which rig |
| `ARM` | `raw`, `order` (default), `order5` | preprocessing: raw 2 kHz windows / order-resampled 8 channels / order-resampled currents + flux/torque with drive-measured f0 |
| `INIT` | `pretrained` (default), `scratch`, `random`, `frozen`, `hil` | where encoder weights come from; `frozen` = no per-motor adaptation, only the density head is fitted |
| `EPOCHS` | default `120` | adaptation epochs per motor |
| `SCORE` | default `flow,maha` | density heads |
| `BUDGET` | default `0` (all) | cap on healthy recordings per motor |
| `SCORE_ONLY=1` | | re-score existing checkpoints without retraining |
| `SUMMARY_ONLY=1` | | only rebuild tables/figures from existing results |
| `BASELINE` | `cnn`, `lstm`, `transformer`, `moment`, `momentzs`, `stats`, `orderbin` | swap the encoder for a baseline under the same protocol (`moment*` needs `MOMENT_HOME` and the HF checkpoint) |

Every option is documented inline in `scripts/pm_per_asset.sh`.

### Using your own dataset

Add a `Dataset` class in `data_provider/data_loader.py` that yields `(window, severity, record_id)`, with severity = 0 for healthy windows, and register it in `data_provider/data_factory.py`. Use `Dataset_Archive` as the template. The rest of the pipeline stays the same.

## License & citation

CC BY-NC-SA 4.0, inherited from the upstream FAT code (non-commercial use only; derivatives under the same license).

```bibtex
@inproceedings{fat2025,
  title     = {FAT: Frequency-Aware Pretraining for Enhanced Time-Series Representation Learning},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2025}
}
```
