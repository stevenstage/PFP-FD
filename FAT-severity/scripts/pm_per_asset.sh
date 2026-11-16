#!/usr/bin/env bash
# Per-asset continued pre-training + density scoring on the archive motors.
#
# Strict single-asset protocol: for each motor, adapt the tdms-pre-trained
# encoder on *that motor's* healthy recordings only, then fit the density on its
# healthy windows and score its fault windows.  No other motor's data is ever
# seen.
#
# GROUP=PM (default) is the six physical motors; GROUP=HIL is the 21 measurable
# hardware-in-the-loop assets.  HIL used to be out of scope because 2-13 healthy
# recordings is too few to adapt 0.7M parameters against -- the healthy-budget
# sweep is what changed that, by turning "too few" from a guess into a measured
# curve the HIL numbers can be read against.  See GROUP below.
set -u

cd "$(dirname "$0")/.." || exit 1

# Paths.  FAT_DATA_ROOT holds the read-only recordings, FAT_CACHE_ROOT the
# checkpoints/results/logs this script writes -- keep the latter off the repo
# volume, a full sweep writes tens of GB.  Defaults are the original layout.
DATA_ROOT="${FAT_DATA_ROOT:-$PWD/data}"
CACHE_ROOT="${FAT_CACHE_ROOT:-$PWD/outputs}"

PT_CKPT="${FAT_CKPT:-$PWD/checkpoints/fat_tdms_pretrained.pth}"
ROOT="$DATA_ROOT/archive"
OUT="$CACHE_ROOT/fat_pretrain_ckpt/"
RES="$CACHE_ROOT/fat_results/"
LOGDIR="$CACHE_ROOT/logs"
mkdir -p "$LOGDIR"
export ROOT RES          # the summary heredocs below read these from the environment

# shared with the pre-training run -- any mismatch makes transfer_weights skip
# encoder layers silently instead of erroring
ARCH="--seq_len 512 --d_model 32 --n_heads 4 --d_ff 256 --e_layers 2"
# GROUP picks the rig.  Only one group is ever indexed: the loop is per-asset,
# so the other group's CSVs are wasted work, and a narrower index is one less
# thing to go wrong.
#
#   PM   the six physical motors, 20-40 healthy recordings each.  The main
#        protocol; every number in the report so far is this.
#   HIL  the hardware-in-the-loop rigs, 37 assets but only 2-13 healthy
#        recordings each.  Excluded until now for exactly that reason -- and
#        the healthy-budget curve is what makes it readable rather than
#        unfair: at n=8 the PM assets score 0.742 and at n=16 0.809, so a HIL
#        median of 9 healthy files predicts ~0.75.  Scoring 0.75 here is the
#        protocol reproducing at one third the data, not a failure; scoring
#        0.60 would mean something rig-specific is broken.  Read HIL against
#        the PM *budget curve*, never against the PM all-data number.
GROUP="${GROUP:-PM}"
case "$GROUP" in
  PM)  PFX=pm ;;
  HIL) PFX=hil ;;
  *) echo "unknown GROUP=$GROUP (PM|HIL)"; exit 1 ;;
esac
BASE="--data archive --root_path $ROOT --archive_groups $GROUP \
      --archive_stride 64 --archive_train_ratio 0.8"

# ARM selects the preprocessing.  'raw' is the first run: fixed-time 2 kHz
# windows, 3 currents, RevIN on.  'order' adds the two transforms the
# classification work found necessary -- angular resampling so the fundamental
# sits on bin 4 at every speed, and common-cause normalisation so each channel
# group is divided by an operating-point-only factor.  The latter forces
# --use_revin 0: RevIN is per-window per-channel z-scoring, which is the exact
# operation common normalisation exists to avoid, and it runs last.
#
# BS is set per arm rather than shared.  FAT is channel-independent: the encoder
# sees bs*n_vars sequences, and pretrain() concatenates positive_nums=3 augmented
# copies, so attention allocates bs*n_vars*4 x n_heads x 512 x 512 floats and
# keeps it for backward.  At 8 channels bs=32 asks for 4 GiB per softmax and OOMs
# a 24 GB card.  Measured peaks at 8 channels: bs=12 -> 11.8 GiB, bs=8 -> 8.4,
# bs=6 -> 6.7.  bs=8 is the setting here: it leaves two thirds of the card free,
# so the loop survives sharing the GPU with anything else, which is what actually
# broke the first attempt.  Note the order arm's encoder therefore sees 256
# sequences per step against the raw arm's 96 -- the two arms are matched on
# preprocessing, not on effective batch.
ARM="${ARM:-order}"
case "$ARM" in
  raw)   DATA="$BASE --archive_channels currents --archive_norm none"
         ARCH="$ARCH --enc_in 3 --use_revin 1"; BS=32; SBS=64 ;;
  order) DATA="$BASE --archive_channels core --archive_norm common \
                --archive_order_norm 1 --archive_n_cyc 4"
         ARCH="$ARCH --enc_in 8 --use_revin 0"; BS=8; SBS=32 ;;
  # order5 is 'order' with two physics corrections and nothing else changed:
  #   - the three line voltages are dropped.  They are the GRID side of the
  #     drive (fundamental fixed at 49.9 Hz while the motor runs 10-50 Hz), so
  #     they carry no winding asymmetry (c = 0.50) yet took 3/8 of the head's
  #     weight, and after resampling at the motor's f0 their 50 Hz line sweeps
  #     the order axis with the operating point.
  #   - f0 is the drive's measured output frequency, not the file name's set
  #     point (2-4 % off on five of six machines).
  # Iu/Iv/Iw are kept as three phases rather than Clarke alpha/beta on purpose:
  # the encoder is channel-independent and pools away phase, and three
  # per-phase magnitudes |I1 + a^k I2| determine the negative-sequence phasor
  # where two (|alpha|, |beta|) cannot.  BS stays 8 to match 'order' step for
  # step; 5 channels use ~5/8 of its memory.
  order5) DATA="$BASE --archive_channels currents_flux --archive_norm common \
                 --archive_order_norm 1 --archive_n_cyc 4 --archive_f0 drive"
          ARCH="$ARCH --enc_in 5 --use_revin 0"; BS=8; SBS=32 ;;
  *) echo "unknown ARM=$ARM (raw|order|order5)"; exit 1 ;;
esac

# ---------------------------------------------------------------------------
# BASELINE swaps the feature extractor and holds EVERYTHING else fixed: same
# loader, same per-asset healthy-only split, same Ledoit-Wolf head, same
# c-index, same operating-plane coverage.  That is what makes the rows
# comparable -- a difference between two rows of the benchmark cannot be a
# difference in protocol, because there is only one protocol.
#
# Every baseline is fitted on healthy windows only, which is NOT how the
# literature reports these.  The supervised versions (a 45-class CNN, an SVR on
# severity) would win, and would win for information the deployed system does
# not have: a severity label does not exist before the fault does.  Scoring
# them here would answer "what are labels worth", a different question.
#
#   cnn lstm transformer   bottleneck autoencoder on this motor's healthy
#                          windows -- the same stage, data and epoch budget
#                          FAT's adapt gets, so the row isolates the trunk.
#   moment                 MOMENT-1-base (110M, vs FAT's 0.7M) fine-tuned by
#                          its own masked-reconstruction objective on the same
#                          healthy windows.  20 epochs, not 120: annealing a
#                          110M model for 120 epochs over ~1000 windows is
#                          fitting the window set, not the machine.
#   momentzs               the same weights frozen, no adaptation.  Free, and
#                          it is the number a foundation-model claim actually
#                          rests on -- if zero-shot matches fine-tuned, the
#                          per-asset stage is doing nothing for it.
#   stats                  8 textbook condition-monitoring statistics per
#                          channel (rms, kurtosis, crest, ...).  No parameters.
#   orderbin               log magnitude at order bins 1 and 2 per channel, 16
#                          numbers.  No parameters, no GPU, no training -- this
#                          is what a drive can compute in its own idle cycles,
#                          so it is the row an encoder has to actually beat.
#
# The name lands in the tag, hence in the summary's existing init column, with
# no parser change -- same trick INIT=hil uses.  Keep them single-token: the
# parser splits the tag on '_' and would drop the tail of a two-token name.
BASELINE="${BASELINE:-}"
MODEL=FAT
MODEL_ARGS=""
# Defaults are collected here and only applied below the case block, so that an
# explicit SCORE=/FEAT_PCA=/ALR=/EPOCHS= on the command line still wins over the
# per-baseline default.  Setting them with :- before the case would make the
# first assignment non-empty and silently swallow every later one.
SCORE_DEFAULT="flow,maha"
FEAT_PCA_DEFAULT=0
# 5e-5 is FAT's adapt rate, chosen for a run that STARTS from pre-trained
# weights.  A baseline trunk starts from random init, so leaving it there would
# handicap the comparison on the optimiser rather than on the architecture.
ALR_DEFAULT=5e-5
if [ -n "$BASELINE" ]; then
  MODEL=Baseline
  # every baseline gets all three heads in one pass: ocsvm is what makes the
  # stats row the SVM row, and having it on every row turns the head into a
  # second axis of the table for free (it is seconds on ~1000 windows)
  SCORE_DEFAULT="flow,maha,ocsvm"
  case "$BASELINE" in
    cnn|lstm|transformer)
      MODEL_ARGS="--baseline $BASELINE"
      INIT="${INIT:-scratch}"
      ALR_DEFAULT=1e-3 ;;
    moment)
      MODEL_ARGS="--baseline moment --moment_size ${MOMENT_SIZE:-base}"
      INIT="${INIT:-scratch}"
      # 110M params: 1e-3 would wash out the pre-trained weights, which are the
      # one thing this row is meant to be measuring
      ALR_DEFAULT=5e-5
      EPOCHS_DEFAULT=20
      # 8 channels x 768 dims = 6144 features against ~1000 healthy windows.
      # Ledoit-Wolf would be shrinking a covariance estimated from six times
      # fewer samples than dimensions, which measures the estimator rather
      # than the encoder.  PCA to FAT's own 256 puts the head's job on equal
      # footing instead of handicapping the biggest model.
      FEAT_PCA_DEFAULT=256 ;;
    momentzs)
      MODEL_ARGS="--baseline moment --moment_size ${MOMENT_SIZE:-base}"
      INIT="${INIT:-random}"
      FEAT_PCA_DEFAULT=256 ;;
    stats|orderbin)
      MODEL_ARGS="--baseline $BASELINE"
      # no parameters, so there is nothing to adapt: INIT=random is exactly the
      # right plumbing (no checkpoint load, no training, frozen at score time)
      INIT="${INIT:-random}" ;;
    *) echo "unknown BASELINE=$BASELINE (cnn|lstm|transformer|moment|momentzs|stats|orderbin)"; exit 1 ;;
  esac
  TAG_INIT="${TAG_INIT-$BASELINE}"
fi
SCORE="${SCORE:-$SCORE_DEFAULT}"
FEAT_PCA="${FEAT_PCA:-$FEAT_PCA_DEFAULT}"
ALR="${ALR:-$ALR_DEFAULT}"
OCSVM_NU="${OCSVM_NU:-0.05}"

# Per-asset healthy data is ~900-1800 windows, i.e. 28-55 steps per epoch, so an
# epoch here is ~30x cheaper than a tdms epoch.  pretrain() has no early
# stopping: it runs every epoch and keeps the best-val checkpoint, so a high
# count costs wall-clock but does not risk shipping an overfitted encoder.
# CosineAnnealingLR uses T_max = pretrain_epochs, so the schedule stretches to
# match automatically.
EPOCHS="${EPOCHS:-${EPOCHS_DEFAULT:-120}}"

# ---------------------------------------------------------------------------
# FLEET=1 is a different stage, not a different arm: ONE self-supervised pass
# over every HIL asset pooled, producing ONE encoder that the per-asset PM loop
# can then start from (INIT=hil).  It exits when done; the per-asset loop below
# never runs in the same invocation.
#
# Why this is a corpus and not a protocol violation: pre-training reads no
# severity label, and the PM motors are not in it.  The rule it does impose is
# that this encoder must never be used to score HIL -- see --archive_pretrain_all.
#
# Preprocessing is deliberately NOT the ARM config.  The fleet pass feeds the
# encoder fixed-time 2 kHz windows of all 8 core channels with no order
# resampling and no common normalisation: the point of an in-domain corpus is
# to let the encoder learn what motor signals look like across 37 rigs and the
# full speed range, and order resampling would collapse the speed axis that
# makes the corpus diverse.  RevIN stays ON here because it is the only thing
# standing between the encoder and an 8-channel input whose amplitudes span
# five orders of magnitude (line voltages ~1e2, flux/torque ~4e-3); without it
# the voltages are the only channel the encoder can see.  The PM stage keeps
# its own `order` preprocessing, so the two stages differ in the time axis and
# the normalisation -- a smaller gap than tdms->PM, which differs in the rig too.
FLEET="${FLEET:-0}"
FLEET_TAG="${FLEET_TAG:-hil_fleet}"
# Include the fault recordings.  Measured: 443 train-side recordings and 10632
# windows with them against 237 and 5688 without, so the corpus is 1.9x bigger
# for free -- and a fleet's history genuinely does contain the machines that
# later failed.  FLEET_FAULTY=0 restricts the pass to healthy recordings if the
# cleaner story is wanted.
FLEET_FAULTY="${FLEET_FAULTY:-1}"
# 10632 windows x 8 channels ~ 85k sequences, i.e. 665 steps/epoch at bs 16.
# A per-asset PM adapt is 220 steps/epoch x 120 = 26.4k steps, so 40 epochs
# here (26.6k) matches it on gradient steps while seeing six times the data.
# The count is also the SCHEDULE: CosineAnnealingLR uses T_max =
# pretrain_epochs, so lr anneals to ~0 exactly at the end of whatever is set
# here -- raising it stretches the schedule rather than appending to it.
# pretrain() has no early stopping and keeps the best-val checkpoint, so a
# higher count costs wall-clock without risking an overfitted encoder.
#
# Note the fixed-time windows also keep the 25 recordings that order resampling
# drops for being too short below f0 = 4 Hz: no order axis, no minimum speed.
FLEET_EPOCHS="${FLEET_EPOCHS:-40}"
# 8 channels, and pretrain() concatenates positive_nums=3 augmented copies, so
# attention holds bs*n_vars*4 x n_heads x 512 x 512.  Measured on the order
# arm: bs=8 -> 8.4 GiB, bs=12 -> 11.8, i.e. ~0.85 GiB per unit over a 1.6 GiB
# base, so bs=16 -> ~15.2 GiB and a 24 GB card keeps 9 GB spare.
#
# The per-asset loop runs at 8 to survive sharing the GPU; this is one run and
# does not have to.  Size is a quality knob here rather than only a throughput
# one: negatives are drawn WITHIN the batch -- FFT_sim scores all bs*n_vars
# flattened sequences and negative_nums=1 takes the single most similar -- so
# the pool goes from 64 sequences at bs 8 to 128 at bs 16 and the hardest
# negative gets correspondingly harder.  Batch size cannot leak into the
# transferred weights: the encoder path is LayerNorm throughout, and the only
# BatchNorm (Pooler_Head) is neither saved nor on the encode() path.
FLEET_BS="${FLEET_BS:-16}"
# 5e-5 is the ADAPT lr, correct for continued pre-training from good weights
# and too conservative for random init.  1e-4 is what the tdms encoder this
# arm is compared against was pre-trained with (its run directory records
# pt_0.5_0.0001_20), so matching it keeps the comparison about the CORPUS
# rather than about the optimiser.
FLEET_LR="${FLEET_LR:-1e-4}"

if [ "$FLEET" = 1 ]; then
  CK="$OUT/archive/$FLEET_TAG/ckpt_best_ptmode:${PTMODE:-1}.pth"
  echo "=================================================================="
  echo "fleet pre-training: HIL pooled -> $FLEET_TAG"
  echo "  faults included: $FLEET_FAULTY   epochs: $FLEET_EPOCHS   bs: $FLEET_BS   lr: $FLEET_LR"
  echo "  -> $CK"
  echo "=================================================================="
  # same guard the per-asset loop gets, and it matters more here: this is one
  # multi-hour run, so an OOM eight hours in costs the whole pass
  if command -v nvidia-smi >/dev/null; then
    BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
           | grep -c '^[0-9]\+$' || true)
    if [ "$BUSY" -gt 0 ] && [ "${ALLOW_BUSY_GPU:-0}" != 1 ]; then
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv
      echo "GPU already busy -- kill those, or set ALLOW_BUSY_GPU=1"
      exit 1
    fi
  fi
  # --trs 1 is random init: in-domain pre-training is the thing being tested,
  # so starting from the tdms weights would measure tdms+HIL against tdms and
  # leave the question unanswered.  No --load_checkpoints is passed at all.
  OMP_NUM_THREADS=8 python -u run.py \
    --task_name pretrain --model FAT \
    --data archive --root_path "$ROOT" --archive_groups HIL \
    --archive_channels core --archive_norm none \
    --archive_stride 64 --archive_train_ratio 0.8 \
    --archive_pretrain_all "$FLEET_FAULTY" \
    --seq_len 512 --d_model 32 --n_heads 4 --d_ff 256 --e_layers 2 \
    --enc_in 8 --use_revin 1 \
    --trs 1 --freeze 0 \
    --pretrain_checkpoints "$OUT" \
    --pretrain_epochs "$FLEET_EPOCHS" --batch_size "$FLEET_BS" \
    --learning_rate "$FLEET_LR" --pt_select total --num_workers 0 \
    --exp_name "$FLEET_TAG" \
    2>&1 | tee "$LOGDIR/${FLEET_TAG}_pretrain.log"
  echo
  if [ -f "$CK" ]; then
    echo "fleet encoder written: $CK"
    echo "score PM against it with:  INIT=hil bash $0"
  else
    echo "no checkpoint at $CK -- see $LOGDIR/${FLEET_TAG}_pretrain.log"
    exit 1
  fi
  exit 0
fi

# INIT is orthogonal to ARM: ARM picks the preprocessing, INIT picks where the
# encoder weights come from.  Three settings, each answering a different
# question about what is actually producing the severity ranking.
#
#   pretrained  tdms weights, then 120 epochs of self-supervised adaptation on
#               this motor's healthy recordings.  The main condition.
#   scratch     random weights, same 120 epochs of adaptation.  Isolates the
#               value of the tdms pre-training specifically: if this matches
#               'pretrained', the transferred weights bought nothing and the
#               adaptation (or the preprocessing) is doing the work.
#   random      random weights, NO adaptation, frozen.  A random-projection
#               baseline.  Worth taking seriously rather than treating as a
#               formality: a random attention stack is still a projection of
#               the order-normalised spectrum, and Johnson-Lindenstrauss says a
#               random projection largely preserves linear structure -- so if
#               severity is close to a linear displacement in that spectrum
#               (which the Mahalanobis control beating the flow head on 5 of 6
#               assets already hints at), this can score well.  If it does, the
#               honest reading is that the preprocessing carries the result and
#               the encoder is close to incidental.
#   hil         the HIL fleet encoder FLEET=1 produced, then the same 120
#               epochs of per-asset adaptation.  Identical to 'pretrained' in
#               every respect except where the starting weights came from, so
#               the two rows isolate the PRE-TRAINING SOURCE: tdms is
#               out-of-domain (a different rig, a different acquisition, a
#               different preprocessing), HIL is in-domain (the same archive,
#               the same 2 kHz CSVs, 37 assets the PM motors are not among).
#               If this wins, a fleet of cheap HIL rigs is a better corpus than
#               a large out-of-domain one, which is a claim about what to
#               instrument rather than about architecture.
INIT="${INIT:-pretrained}"
case "$INIT" in
# TRS is the adapt stage, STRS the score stage, and they are NOT the same: the
# scratch arm starts from random weights (adapt TRS=1) but must then load the
# checkpoint that adaptation produced (score STRS=0).  Only the random arm skips
# loading at score time.
#
# 'frozen' is the deployment arm, and it is the only one that answers the
# on-chip question: the source encoder is shipped exactly as pre-trained and
# NEVER adapted, so the only thing fitted per asset is the density head -- a
# mean and a shrunk covariance, which is a recursive update a DSP can run.  It
# sits between 'random' (no pre-training, no adaptation) and 'pretrained'
# (pre-training plus 120 epochs of per-asset adaptation) and isolates what the
# pre-trained weights are worth on their own.
  pretrained) TRS=0; STRS=0; DO_ADAPT=1 ;;
  scratch)    TRS=1; STRS=0; DO_ADAPT=1 ;;
  random)     TRS=1; STRS=1; DO_ADAPT=0 ;;
  frozen)     TRS=0; STRS=0; DO_ADAPT=0 ;;
  hil)        TRS=0; STRS=0; DO_ADAPT=1
              PT_CKPT="$OUT/archive/$FLEET_TAG/ckpt_best_ptmode:${PTMODE:-1}.pth" ;;
  *) echo "unknown INIT=$INIT (pretrained|scratch|random|frozen|hil)"; exit 1 ;;
esac
# The tag carries INIT, so 'hil' lands in the summary's existing init column
# beside 'pretrained' and 'random' with no parser change, and cannot overwrite
# the tdms-sourced results the way a same-named re-run would.
if [ "$INIT" = hil ] && [ ! -f "$PT_CKPT" ]; then
  echo "INIT=hil needs the fleet encoder, which is not there yet:"
  echo "  $PT_CKPT"
  echo "build it with:  FLEET=1 bash $0"
  exit 1
fi

# SCORE_ONLY=1 skips adaptation and re-scores whatever checkpoints are already
# on disk for this (ARM, INIT).  Adaptation is the 9 hours; scoring is ~2 min per
# motor, so this is the way to add a metric, redraw the operating-plane figures,
# or change the density head without paying for the encoder again.  It is NOT
# the same as INIT=random: the checkpoint is still loaded (STRS is untouched),
# only the training is skipped.
SCORE_ONLY="${SCORE_ONLY:-0}"
[ "$SCORE_ONLY" = 1 ] && DO_ADAPT=0

# TAG_INIT names the init component of the run tag -- which is both the
# checkpoint directory and the result filename.  It defaults to INIT, which is
# what a fresh run wants.  The exception is re-scoring the pretrained arm: that
# arm was adapted before the INIT switch existed, so its checkpoints and results
# carry the shorter "pm_<arm>_<asset>" name and INIT=pretrained would look for a
# directory that does not exist.  `TAG_INIT=` (empty) re-scores them in place,
# refreshing the existing rows instead of adding a second near-duplicate set of
# order/pretrained rows to the summary; the parser labels an init-less tag
# 'pretrained' anyway, so the table reads the same either way.
TAG_INIT="${TAG_INIT-$INIT}"

# BUDGET caps how many healthy recordings per motor this pass may EVER see.  0
# is the main protocol (all of them).  BUDGET_STAGE decides what the cap binds:
#
#   both  the honest commissioning curve.  A machine that has been running for
#         n files has n files for BOTH the adaptation and the density head, so
#         both stages get the cap and the encoder is re-adapted at every budget.
#         This is the expensive arm: adaptation cost is linear in n.
#   head  the cheap control.  Reuses the all-data checkpoint and budgets only
#         the head, which separates "the encoder needs healthy data" from "the
#         covariance estimator needs healthy data".  Without it a rising curve
#         cannot be attributed to either.  ~2 min per motor, no training.
#
# The unspent healthy recordings are never fitted on and are scored as held-out
# healthy, so below full budget `*_auc_ho` is a genuine held-out number -- the
# only one in this package, since at full budget the head fits on 100% of the
# healthy windows it is then asked to separate.
BUDGET="${BUDGET:-0}"
BUDGET_STAGE="${BUDGET_STAGE:-both}"
BUDGET_SEED="${BUDGET_SEED:-0}"
case "$BUDGET_STAGE" in
  both) ;;
  head) DO_ADAPT=0 ;;
  *) echo "unknown BUDGET_STAGE=$BUDGET_STAGE (both|head)"; exit 1 ;;
esac

# SUMMARY_ONLY=1 skips every motor and only re-runs the tables and figures over
# whatever is already on disk.  The d_cond and budget blocks below read
# records_*.csv and density_*.csv, so they need no GPU and no checkpoint.
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"

# PM is six named motors.  HIL is 37 assets of which only some are measurable,
# so the list is derived from the index rather than pasted in -- pasting it
# would go stale the moment a recording is added, and the gate is the thing
# that has to be auditable, not the names.
#
# The gate, which is the one from the classification side (single_motor.py:165,
# MIN_FAULTY=6 / MIN_HEALTHY=2 / MIN_F0=4):
#   >= 6 faulty recordings   below this a per-asset rank statistic is noise
#   >= 2 healthy recordings  one file cannot give a train/val split
#   >= 2 severity levels     with one level there is nothing to rank
#   f0 >= 4 Hz               not a taste threshold: a HIL recording is ~2003
#                            samples at 2 kHz, and order resampling rescales it
#                            by f0*seq_len/n_cyc/FS, so one 512-sample window
#                            survives only above f0 = 512*4*2000/(2003*512) ~
#                            4.0 Hz.  Below it the loader silently drops the
#                            file, which would make these counts optimistic.
# 21 of the 37 HIL assets pass, with 2-13 healthy recordings (median 9).
if [ "$GROUP" = PM ]; then
  # Names follow the 2026-10 archive.  The 7.5 kW induction motor that earlier
  # results call Motor_6_7500W_IM is the SAME machine, renamed Motor_7 there;
  # Motor_6 is now a 2.2 kW PMSM that was not in the earlier archive at all.
  # Old result files keep their old asset name -- do not pool across the rename.
  ASSETS=(
    Motor_1_370W_IM
    Motor_2_370W_PMSM
    Motor_3_7500W_PMSM
    Motor_4_2200W_PMSM
    Motor_5_2200W_PMSM
    Motor_6_2200W_PMSM
    Motor_7_7500W_IM
  )
elif [ "$SUMMARY_ONLY" = 1 ]; then
  ASSETS=()                # redrawing figures: indexing 538 CSVs buys nothing
else
  mapfile -t ASSETS < <(OMP_NUM_THREADS=1 PYTHONPATH=. python - <<'SEL'
import os
from data_provider.data_loader import Dataset_Archive as D
idx = D._build_index(os.environ['ROOT'], ['HIL'])
idx = idx[idx['f0'] >= 4.0]
for a, g in sorted(idx.groupby('asset')):
    sev = g['severity']
    if (sev > 0).sum() >= 6 and (sev == 0).sum() >= 2 and sev[sev > 0].nunique() >= 2:
        print(a)
SEL
  )
  if [ "${#ASSETS[@]}" -eq 0 ]; then
    echo "HIL asset discovery returned nothing -- is $ROOT/'HIL Experiments' there?"
    exit 1
  fi
  echo "GROUP=HIL: ${#ASSETS[@]} assets pass the measurability gate"
fi

# ONLY restricts the loop to a comma-separated subset, for a smoke test before
# committing hours to 21 assets.  No quarantining of the result keys is needed
# (unlike the classification side's --motors): every tag here is per-asset, so a
# partial run writes a subset of the same files a full run would, and the later
# full run overwrites them rather than being polluted by them.
if [ -n "${ONLY:-}" ]; then
  mapfile -t ASSETS < <(printf '%s\n' "${ASSETS[@]}" | grep -Fx -f <(tr ',' '\n' <<<"$ONLY"))
  echo "ONLY: restricted to ${#ASSETS[@]} asset(s): ${ASSETS[*]}"
  [ "${#ASSETS[@]}" -eq 0 ] && { echo "ONLY matched no asset -- names must be exact"; exit 1; }
fi

# Refuse to start on a busy GPU.  The first attempt failed with OOM at a batch
# size that fits in half the card, purely because a leftover run.py from an
# earlier launch was still holding 15 GB.  Failing loudly here beats four
# motors quietly dying one by one.
# SUMMARY_ONLY only reads csvs, so it must not be gated on a card being free --
# or on a card existing at all.  Note also that nvidia-smi is present but
# card-less on CPU instances, where it prints "No devices were found" on stdout;
# counting lines would read that one line as one busy process, so the pids are
# filtered to digits.
if [ "$SUMMARY_ONLY" != 1 ] && command -v nvidia-smi >/dev/null; then
  BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
         | grep -c '^[0-9]\+$' || true)
  if [ "$BUSY" -gt 0 ]; then
    echo "GPU already has $BUSY process(es) on it:"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv
    echo "kill them first, or set ALLOW_BUSY_GPU=1 to override"
    [ "${ALLOW_BUSY_GPU:-0}" = 1 ] || exit 1
  fi
fi

[ "$SUMMARY_ONLY" = 1 ] && ASSETS=()

for A in ${ASSETS[@]+"${ASSETS[@]}"}; do
  # two tags, because a head-only budget scores a checkpoint that was adapted
  # under a different one: ATAG names the checkpoint directory, TAG names the
  # results.  They coincide whenever the adaptation was budgeted the same way
  # the head is, which is every case except BUDGET_STAGE=head.
  TAGBASE="${PFX}_${ARM}${TAG_INIT:+_${TAG_INIT}}"
  if [ "$BUDGET" -gt 0 ] && [ "$BUDGET_STAGE" = both ]; then
    ATAG="${TAGBASE}_b${BUDGET}_${A}"; TAG="$ATAG"
  elif [ "$BUDGET" -gt 0 ]; then
    ATAG="${TAGBASE}_${A}";            TAG="${TAGBASE}_h${BUDGET}_${A}"
  else
    ATAG="${TAGBASE}_${A}";            TAG="$ATAG"
  fi
  # Where the score stage loads its encoder from.  Normally that is whatever
  # this pass just adapted, under archive/<ATAG>.  INIT=frozen never adapts --
  # it scores the source checkpoint itself -- so the path has to name PT_CKPT's
  # own directory instead (tdms/all3_full, or archive/<FLEET_TAG> when PT_CKPT
  # is the fleet encoder).  Derived from PT_CKPT rather than hardcoded so the
  # two stay in step if FAT_CKPT is overridden.
  SPT_DS=archive; SPT_NAME="$ATAG"
  if [ "$INIT" = frozen ]; then
    SPT_NAME="$(basename "$(dirname "$PT_CKPT")")"
    SPT_DS="$(basename "$(dirname "$(dirname "$PT_CKPT")")")"
  fi
  # Fail fast when this pass will not create the checkpoint it then has to load
  # (BUDGET_STAGE=head and SCORE_ONLY both skip adaptation).  Otherwise every
  # motor in the loop dies one by one on the same FileNotFoundError, five
  # minutes apart, and the real cause -- a tag that names a directory nobody
  # ever wrote -- is buried in six identical tracebacks.
  if [ "$DO_ADAPT" = 0 ] && [ "$STRS" = 0 ]; then
    CK="$OUT/$SPT_DS/$SPT_NAME/ckpt_best_ptmode:${PTMODE:-1}.pth"
    if [ ! -f "$CK" ]; then
      echo "no checkpoint for this tag: $CK"
      ALT="${PFX}_${ARM}_${A}"
      if [ -f "$OUT/archive/$ALT/ckpt_best_ptmode:${PTMODE:-1}.pth" ]; then
        echo "  but $ALT exists -- the pretrained arm was adapted before the"
        echo "  INIT switch, so its tag carries no init token.  Re-run with"
        echo "  TAG_INIT= (empty) to score those checkpoints:"
        echo "    BUDGET=$BUDGET BUDGET_STAGE=$BUDGET_STAGE INIT=$INIT TAG_INIT= bash $0"
      else
        echo "  adapt it first (BUDGET_STAGE=both, or a plain BUDGET=0 run)"
      fi
      exit 1
    fi
  fi

  echo "=================================================================="
  echo "[$(date +%H:%M:%S)] $A  -> adapt (arm=$ARM init=$INIT budget=$BUDGET/$BUDGET_STAGE)"
  echo "  model=$MODEL $MODEL_ARGS  epochs=$EPOCHS lr=$ALR bs=$BS"
  echo "  score=$SCORE  feat_pca=$FEAT_PCA  tag=$TAG"
  echo "=================================================================="

  # DRY=1 resolves every knob and prints the tag and flags without touching the
  # GPU.  Worth having now that a run is picked out by three interacting
  # variables (ARM, INIT, BASELINE), each of which silently redefines the
  # others' defaults: it is cheaper to read the resolved line than to discover
  # from the results filename nine hours later that INIT defaulted differently
  # than intended.
  if [ "${DRY:-0}" = 1 ]; then continue; fi

  if [ "$DO_ADAPT" = 0 ]; then
    echo "  no adaptation this pass (init=$INIT score_only=$SCORE_ONLY)"
  else
  OMP_NUM_THREADS=8 python -u run.py \
    --task_name pretrain --model $MODEL $MODEL_ARGS $DATA $ARCH \
    --archive_assets "$A" \
    --load_checkpoints "$PT_CKPT" --trs "$TRS" --freeze 0 \
    --pretrain_checkpoints "$OUT" \
    --pretrain_epochs "$EPOCHS" --batch_size "$BS" --learning_rate "$ALR" \
    --archive_budget "$BUDGET" --archive_budget_seed "$BUDGET_SEED" \
    --pt_select total --num_workers 0 --exp_name "$ATAG" \
    > "$LOGDIR/${TAG}_adapt.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "  adapt FAILED, see $LOGDIR/${TAG}_adapt.log"; tail -5 "$LOGDIR/${TAG}_adapt.log"; continue
  fi
  grep -E 'unmatched_layers' "$LOGDIR/${TAG}_adapt.log" | tail -1
  grep -E '^Epoch: ' "$LOGDIR/${TAG}_adapt.log" | tail -1
  # the save message names whichever metric --pt_select chose, not the literal
  # word "loss", so match on "decreased"
  SAVES=$(grep -c 'decreased' "$LOGDIR/${TAG}_adapt.log")
  echo "  best-val epoch: $SAVES saves, last at $(grep 'decreased' "$LOGDIR/${TAG}_adapt.log" | tail -1 | grep -oE 'epoch[0-9]+')"
  fi

  # The main run scored both the best-val and the final encoder and they agreed
  # to three decimals on all six motors, so the controls score 'best' only.
  # INIT=random has no checkpoint at all: --trs 1 makes _build_model skip the
  # load, so the path is never opened and the encoder stays at its init.
  # keyed off INIT, not DO_ADAPT: under SCORE_ONLY the pretrained arm still
  # loads ckpt_best and must keep writing to the 'best' tag, or a re-score would
  # land beside its own earlier results instead of refreshing them
  SELS="best"; [ "$INIT" = random ] && SELS="rand"
  for SEL in $SELS; do
    echo "[$(date +%H:%M:%S)] $A  -> score ($SEL)"
    OMP_NUM_THREADS=8 python -u run.py \
      --task_name density --model $MODEL $MODEL_ARGS $DATA $ARCH \
      --archive_assets "$A" \
      --pretrain_checkpoints "$OUT" --pretrain_dataset "$SPT_DS" --exp_name_pt "$SPT_NAME" \
      --transfer_checkpoints "ckpt_best_ptmode:{}.pth" --trs "$STRS" \
      --checkpoints "$RES" --freeze 1 \
      --archive_budget "$BUDGET" --archive_budget_seed "$BUDGET_SEED" \
      --score "$SCORE" --pool mean --feat_pca "$FEAT_PCA" --ocsvm_nu "$OCSVM_NU" \
      --flow_epochs 200 --flow_steps 20 \
      --batch_size "$SBS" --num_workers 0 --exp_name "${TAG}_${SEL}" \
      > "$LOGDIR/${TAG}_score_${SEL}.log" 2>&1
    if [ $? -ne 0 ]; then
      echo "  score($SEL) FAILED, see $LOGDIR/${TAG}_score_${SEL}.log"
      tail -5 "$LOGDIR/${TAG}_score_${SEL}.log"; continue
    fi
    grep -E '^  (flow|maha|ocsvm)' "$LOGDIR/${TAG}_score_${SEL}.log"
  done
done

echo
echo "=================================================================="
echo "per-asset summary ($GROUP)"
echo "=================================================================="
# PFX reaches the heredoc through the environment, not through expansion: the
# delimiter is quoted so the python below is verbatim, which is what keeps the
# f-strings and $-free regexes readable.
PFX="$PFX" GROUP="$GROUP" python - <<'PY'
import glob, os, re, numpy as np, pandas as pd
RES = os.environ.get('RES', 'outputs/fat_results').rstrip('/')
# every table, csv and figure below is namespaced by rig, so a HIL pass cannot
# overwrite the PM results and the two never land in one median
PFX, GROUP = os.environ.get('PFX', 'pm'), os.environ.get('GROUP', 'PM')


def parse(path, prefix):
    """Recover (arm, init, budget, stage, asset, ckpt) from a result filename.

    The stem is "<arm>_<init>[_b<n>|_h<n>]_<asset>_<sel>".  Three earlier tag
    shapes are still on disk and all are wanted in the table, so parse rather
    than assume: the very first run wrote "<asset>_<sel>" (label it
    raw/pretrained), the run before INIT existed wrote "<arm>_<asset>_<sel>",
    and an unbudgeted run carries no b/h token at all (budget 0 = all healthy
    recordings).  b<n> = both stages budgeted, h<n> = head only.
    """
    stem = os.path.basename(path)[len(prefix):-len('.csv')]
    sel = re.search(r'_(best|final|rand)$', stem)
    head = stem[:sel.start()] if sel else stem
    pre, _, asset = head.partition('Motor')
    if not asset:                      # no "Motor" in the name: unparseable
        return None
    pre = [p for p in pre.rstrip('_').split('_') if p]
    bud = [p for p in pre if re.fullmatch(r'[bh]\d+', p)]
    pre = [p for p in pre if p not in bud]
    return dict(arm=pre[0] if pre else 'raw',
                init=pre[1] if len(pre) > 1 else 'pretrained',
                budget=int(bud[0][1:]) if bud else 0,
                stage=('both' if not bud else
                       'both' if bud[0][0] == 'b' else 'head'),
                asset='Motor' + asset,
                ckpt=sel.group(1) if sel else 'best')


rows = []
for p in sorted(glob.glob(f'{RES}/archive/{PFX}_*/density_{PFX}_*.csv')):
    tag = parse(p, f'density_{PFX}_')
    if tag is None:
        continue
    d = pd.read_csv(p)
    for k, v in tag.items():
        d[k] = v
    rows.append(d)
if not rows:
    raise SystemExit('no result csvs written')
df = pd.concat(rows, ignore_index=True)
show = ['arm', 'init', 'budget', 'stage', 'asset', 'ckpt', 'n_healthy', 'n_faulty',
        'flow_c_rec', 'flow_spearman_rec', 'flow_auc_rec', 'flow_cover',
        'flow_worst', 'flow_dstar',
        'maha_c_rec', 'maha_spearman_rec', 'maha_auc_rec', 'maha_cover',
        'maha_worst', 'maha_dstar',
        'maha_D_c_rec', 'maha_D_cover', 'maha_D_worst', 'maha_D_dstar',
        'maha_W_c_rec', 'maha_W_cover', 'maha_W_worst', 'maha_W_dstar',
        'ocsvm_c_rec', 'ocsvm_spearman_rec', 'ocsvm_auc_rec', 'ocsvm_cover',
        'ocsvm_worst', 'ocsvm_dstar']
show = [c for c in show if c in df.columns]
print(df[show].sort_values(['arm', 'init', 'budget', 'asset', 'ckpt'])
      .to_string(index=False))
agg = [c for c in show if c.endswith(('_rec', '_cover', '_worst', '_dstar'))]
print('\nmedian over the six motors, by arm / init / budget / checkpoint:')
print(df.groupby(['arm', 'init', 'budget', 'stage', 'ckpt'])[agg]
      .median().to_string())
out = f'{RES}/{PFX}_per_asset_summary.csv'
df.to_csv(out, index=False)
print(f'\n-> {out}')

# ---------------------------------------------------------------- figures
# The same statistic as the *_cover / *_worst columns above, drawn instead of
# reduced to two numbers.  A global c-index of 0.85 can be carried entirely by
# the easy corner of a machine's envelope and still read as success; only the map
# says whether it is, and where the holes are.  Grid, radius and threshold come
# from exp_fat.plane_map -- the same function density() calls -- so the figure
# and the table cannot drift apart.
#
# One figure per scorer, rows = machines, columns = (arm, init).  Columns rather
# than separate figures because the comparison the report rests on is
# pretrained vs its controls, and four rows apart is where it stops being
# readable.  Drawn from records_*.csv, so this block needs no GPU and can be
# re-run at a different radius by editing RADIUS below.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from exp.exp_fat import plane_map, fleet_plane, pair_curve, DCOND_GRID

THR, RADIUS, N_MIN = 0.70, 0.75, 8
# COVER_STAT picks what a cell of the operating plane reports.  'c' (default)
# is the local c-index every number so far was computed with; 'rho' is the
# local Spearman rho, the statistic a severity indicator is judged by.
#
# They are NOT interchangeable at a fixed threshold: chance is 0.5 for c and 0
# for rho, so the same THR=0.70 asks for tau=0.4 under 'c' and for something
# near c=0.76 under 'rho'.  Switching moves the statistic AND the bar, so the
# figure labels itself with which one it used -- six months from now the png
# has to be self-describing or the two generations of figures get mixed up.
COVER_STAT = os.environ.get('COVER_STAT', 'c')
SLAB = 'Spearman rho' if COVER_STAT == 'rho' else 'c-index'
# the colour scale has to move with the statistic: rho runs -1..1 and a
# cell at rho -0.4 is ANTI-correlated with severity, which is a different
# failure from merely weak.  Clipping it at 0.3 would paint the two the
# same red and hide the only cells worth investigating.
VMIN = -0.6 if COVER_STAT == 'rho' else 0.3
# rho figures get their own filenames.  The two criteria are not versions
# of one number, and a png that silently replaced its predecessor is how a
# report ends up with a caption describing a figure it no longer contains.
FSFX = '_rho' if COVER_STAT == 'rho' else ''
# HIL gets a different plane.  Its assets carry 6-13 faulty recordings, which
# cannot put N_MIN of them inside RADIUS while the cell is still local: the
# per-asset fixed-radius map comes back with ZERO populated cells on all 21
# assets, so there is nothing to draw and nothing to read.  The classification
# side hit this first and answered it by pooling the fleet into one plane and
# taking the k nearest (hil_severity/single_motor.py:plane_geometry); the same
# k and cap put 452 of 676 cells in range here, with a median of 10 distinct
# machines behind each.  See fleet_plane() for why this is a different
# statistic and not a looser version of the same one.
K_FLEET, MAXD_FLEET = 12, 0.6
# one colour per init, shared by every figure below so a line means the same
# thing wherever it appears
COLOUR = {'pretrained': '#08519c', 'scratch': '#238b45', 'random': '#a50f15'}
# inits dropped from the FIGURES only -- they stay in every table above and in
# the summary csv.  scratch tracks pretrained closely enough that a third line
# costs readability without changing what the panel says; random is the control
# that has to be visible.
FIG_SKIP = {'scratch'}
# FIG_ARM restricts the figures to one preprocessing arm.  Every arm ever run
# sits in the same results directory, so without it the plane figure gets one
# column per (arm, init) on disk -- order and order5 side by side -- and one row
# per asset name, which after the 2026-10 archive rename includes the old
# Motor_6_7500W_IM as well as its new name Motor_7_7500W_IM.  Tables are not
# affected; they keep every arm.
FIG_ARM = os.environ.get('FIG_ARM', '')
# and the arm goes into the png name, so a filtered figure never overwrites
# the unfiltered one
if FIG_ARM:
    FSFX = f'{FSFX}_{FIG_ARM}'
maps, pts, pairs, fleet = {}, {}, {}, {}
for p in sorted(glob.glob(f'{RES}/archive/{PFX}_*/records_{PFX}_*.csv')):
    tag = parse(p, f'records_{PFX}_')
    if tag is None:
        continue
    if FIG_ARM and tag['arm'] != FIG_ARM:
        continue
    dall = pd.read_csv(p)
    d = dall[dall['severity'] > 0]     # coverage is over faulty recordings only
    # the calibration sd, from the healthy recordings this run was allowed to
    # own -- 'spent' is absent on results written before the budget flag existed,
    # where every healthy recording was spent by definition
    h = dall[(dall['severity'] == 0)
             & (dall['spent'] if 'spent' in dall else True)]
    key = (tag['arm'], tag['init'], tag['ckpt'])
    pts[(key, tag['asset'])] = (d['f0'].to_numpy(), d['load'].to_numpy())
    if tag['budget'] == 0:
        for s in ('flow', 'maha', 'ocsvm', 'maha_D', 'maha_W'):
            if s in d and len(h):
                pairs[(s, key, tag['asset'])] = pair_curve(
                    d[s].to_numpy(), d['severity'].to_numpy(),
                    d['f0'].to_numpy(), d['load'].to_numpy(),
                    h['f0'].to_numpy(), h['load'].to_numpy(), DCOND_GRID, THR)
    if tag['budget'] != 0:
        continue                       # budgeted runs get their own figure below
    # maha_D / maha_W are the two halves of maha; they get their own maps
    # because the whole point of the split is that they can fail in different
    # places, which a summary number hides and a map does not
    for s in ('flow', 'maha', 'ocsvm', 'maha_D', 'maha_W'):
        if s in d:
            maps[(s, key, tag['asset'])] = plane_map(
                d[s].to_numpy(), d['severity'].to_numpy(),
                d['f0'].to_numpy(), d['load'].to_numpy(), RADIUS, N_MIN, THR,
                stat=COVER_STAT)
            # the raw per-asset arrays, kept whole: fleet_plane ranks WITHIN an
            # asset before pooling, so it needs the asset boundaries, not a
            # pre-concatenated table
            fleet.setdefault((s, key), []).append(
                (d[s].to_numpy(), d['severity'].to_numpy(),
                 d['f0'].to_numpy(), d['load'].to_numpy()))

if GROUP == 'HIL' and fleet:
    # rows = scorers, columns = (arm, init), plus one geometry column on the
    # right.  nmot depends only on where the recordings sit, not on what scored
    # them, so drawing it once beside the maps says what a column of identical
    # panels would, in a quarter of the width.
    keys = sorted({k[1] for k in fleet if k[1][1] not in FIG_SKIP})
    rws = [s for s in ('flow', 'maha', 'ocsvm', 'maha_D', 'maha_W')
           if any(k[0] == s for k in fleet)]
    nc = len(keys) + 1
    fig, axes = plt.subplots(len(rws), nc, squeeze=False,
                             figsize=(3.9 * nc, 3.1 * len(rws)))
    geom = None
    for r, s in enumerate(rws):
        for c, key in enumerate(keys):
            ax = axes[r][c]
            got = fleet.get((s, key))
            if got is None:
                ax.set_axis_off()
                continue
            M, fg, lg, cov, worst, ncell, nmot = fleet_plane(
                got, K_FLEET, MAXD_FLEET, THR, stat=COVER_STAT)
            if fg is None:
                ax.set_axis_off()
                continue
            geom = geom or (fg, lg, nmot, got)
            ax.pcolormesh(fg, lg, M, vmin=VMIN, vmax=1.0, cmap='RdYlGn',
                          shading='auto')
            if np.isfinite(M).sum() > 4 and np.nanmax(M) > THR > np.nanmin(M):
                ax.contour(fg, lg, np.nan_to_num(M, nan=0.0), levels=[THR],
                           colors='k', linewidths=0.7, alpha=0.55)
            for _, _, f0p, ldp in got:
                ax.plot(f0p, ldp, 'k.', ms=2.5, alpha=0.35)
            head = ' · '.join(key[:2]) + '\n' if r == 0 else ''
            ax.set_title(f'{head}cover {cov:.2f}   worst {worst:.2f}   '
                         f'{ncell} cells',
                         fontsize=10 if r == 0 else 9,
                         color='#08519c' if key[1] == 'pretrained' else '#a50f15')
            if r == len(rws) - 1:
                ax.set_xlabel('fundamental frequency [Hz]', fontsize=9)
            if c == 0:
                ax.set_ylabel(f'{s}\n\nload [p.u.]', fontsize=9)
            ax.tick_params(labelsize=8)
        ax = axes[r][nc - 1]
        if geom is None:
            ax.set_axis_off()
            continue
        fg, lg, nmot, got = geom
        pc = ax.pcolormesh(fg, lg, nmot, cmap='Blues', shading='auto')
        ax.set_title('distinct machines per cell' if r == 0 else '', fontsize=10)
        ax.tick_params(labelsize=8)
        fig.colorbar(pc, ax=ax, fraction=0.046)
    h = 3.1 * len(rws)
    fig.subplots_adjust(hspace=0.45, wspace=0.28, top=1 - 1.15 / h)
    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(VMIN, 1.0))
    fig.colorbar(sm, ax=[axes[r][c] for r in range(len(rws))
                         for c in range(nc - 1)],
                 label=f'local {SLAB}', fraction=0.016)
    fig.suptitle(
        f'HIL fleet plane: local {SLAB} over ALL assets\' pooled (f0, load) '
        'space\nscores are rank-normalised within each asset first, so a cell '
        'asks whether each machine\'s own ranking agrees with severity there\n'
        f'k = {K_FLEET} nearest, dropped when the farthest exceeds '
        f'{MAXD_FLEET} sd; black contour = {SLAB} {THR:.2f}; '
        'NOT comparable to the per-asset "cover" the PM figure reports',
        fontsize=12, y=1 - 0.12 / h)
    fo = f'{RES}/{PFX}_plane_fleet{FSFX}.png'
    fig.savefig(fo, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'\n  figure -> {fo}   ({len(rws)} scorers x '
          f'{" | ".join("/".join(k[:2]) for k in keys)})')

if GROUP == 'HIL':
    # the per-asset figure below would be a wall of blank axes here
    maps = {}
    print('  per-asset plane figure skipped on HIL -- 6-13 faulty recordings '
          'per asset populate no cell at r = %.2f sd, n_min = %d' % (RADIUS, N_MIN))

if not maps:
    if GROUP != 'HIL':
        print('\nno records_*.csv on disk yet -- re-score with SCORE_ONLY=1 to '
              'write them, then this block draws the operating-plane figures')
else:
    for s in sorted({k[0] for k in maps}):
        cols = sorted({k[1] for k in maps
                       if k[0] == s and k[1][1] not in FIG_SKIP})
        rws = sorted({k[2] for k in maps if k[0] == s})
        if not cols:
            continue
        fig, axes = plt.subplots(len(rws), len(cols), squeeze=False,
                                 figsize=(3.9 * len(cols), 3.1 * len(rws)))
        for r, a in enumerate(rws):
            for c, key in enumerate(cols):
                ax = axes[r][c]
                got = maps.get((s, key, a))
                if got is None or got[1] is None:
                    ax.set_axis_off()
                    continue
                M, fg, lg, cov, worst, ncell = got
                ax.pcolormesh(fg, lg, M, vmin=VMIN, vmax=1.0, cmap='RdYlGn',
                              shading='auto')
                # the threshold as a boundary, so "the covered part of the
                # envelope" is a region rather than something the eye has to
                # threshold out of a continuous colour map
                if np.isfinite(M).sum() > 4 and np.nanmax(M) > THR > np.nanmin(M):
                    ax.contour(fg, lg, np.nan_to_num(M, nan=0.0), levels=[THR],
                               colors='k', linewidths=0.7, alpha=0.55)
                f0p, ldp = pts[(key, a)]
                ax.plot(f0p, ldp, 'k.', ms=2.5, alpha=0.35)
                head = ' · '.join(key[:2]) + '\n' if r == 0 else ''
                ax.set_title(f'{head}cover {cov:.2f}   worst {worst:.2f}   '
                             f'{ncell} cells',
                             fontsize=10 if r == 0 else 9,
                             color='#08519c' if key[1] == 'pretrained' else '#a50f15')
                if r == len(rws) - 1:
                    ax.set_xlabel('fundamental frequency [Hz]', fontsize=9)
                if c == 0:
                    ax.set_ylabel(f'{a}\n\nload [p.u.]', fontsize=9)
                ax.tick_params(labelsize=8)
        # the caption is three fixed lines, so the space it needs is a fixed
        # number of inches, not a fixed fraction -- at 2 rows a fraction that
        # works for 6 puts the caption through the top row of panel titles
        h = 3.1 * len(rws)
        fig.subplots_adjust(hspace=0.45, wspace=0.22, top=1 - 0.95 / h)
        sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(VMIN, 1.0))
        fig.colorbar(sm, ax=axes.ravel().tolist(), label=f'local {SLAB}',
                     fraction=0.016)
        fig.suptitle(
            f'{s}: local {SLAB} on each motor\'s own (f0, load) plane\n'
            f'green = severity ranked correctly there; black contour = {SLAB} {THR:.2f}; '
            f'"cover" = fraction of populated cells inside it, "worst" = its minimum\n'
            f'r = {RADIUS} sd, n_min = {N_MIN} faulty recordings per cell; '
            f'dots = the faulty recordings that define the envelope',
            fontsize=12, y=1 - 0.10 / h)
        fo = f'{RES}/{PFX}_plane_{s}{FSFX}.png'
        fig.savefig(fo, dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'  figure -> {fo}   ({len(rws)} motors x '
              f'{" | ".join("/".join(k[:2]) for k in cols)})')

# ------------------------------------------------------- d_cond pair curves
# The plane figure puts the distance on the recording; this one puts it on the
# PAIR, which is where a c-index actually lives.  The question it answers is the
# one a monitoring system asks: may I compare today's reading with last month's,
# taken at a different speed and load?  d* is the largest separation at which
# the answer is still yes.  Same records_*.csv, same threshold, no GPU.
if pairs:
    for s in sorted({k[0] for k in pairs}):
        cols = sorted({k[1] for k in pairs if k[0] == s})
        rws = sorted({k[2] for k in pairs if k[0] == s})
        # the table below keeps every arm; only the figure is thinned
        fcols = [k for k in cols if k[1] not in FIG_SKIP]
        print(f'\n=== cumulative pair c-index, {s}: pairs whose two recordings '
              f"were run <= x apart in the machine's own (f0, load) sd")
        print(f'    cell = c / scorable pairs;  d* = largest x at which this and '
              f'every smaller x clears {THR:.2f}')
        hdr = ' '.join((f'<={x:g}' if x < 90 else 'all').rjust(12)
                       for x in DCOND_GRID)
        print(f'{"motor":22s}{"arm":>18} | {hdr}{"d*":>7}{"d* in Hz":>10}')
        for a in rws:
            for key in cols:
                got = pairs.get((s, key, a))
                if got is None:
                    continue
                cum, npair, dstar, sf, sl = got[:5]
                cells = ' '.join(
                    (f'{c:.3f}/{n}' if np.isfinite(c) else f'-/{n}').rjust(12)
                    for c, n in zip(cum, npair))
                # d* >= 90 is the sentinel for "never dropped below thr, not
                # even on the all-pairs bin" -- there is no finite radius to
                # report, and 99 * sf Hz would be a fabricated number
                if not np.isfinite(dstar):
                    tail = f'{"undef":>7}{"-":>10}'
                elif dstar >= 90:
                    tail = f'{"all":>7}{"-":>10}'
                else:
                    tail = f'{dstar:7.2f}{dstar * sf:10.1f}'
                print(f'{a:22s}{"/".join(key[:2]):>18} | {cells}' + tail)

        fig, axes = plt.subplots(1, len(rws), squeeze=False, sharey=True,
                                 figsize=(2.8 * len(rws), 3.6))
        # 'all pairs' is at x = 99; drawn at 3.6 so it stays on the axis as the
        # off-scale rightmost point rather than compressing everything else
        xp = np.where(np.array(DCOND_GRID) < 90, DCOND_GRID, 3.6)
        for c, a in enumerate(rws):
            ax = axes[0][c]
            for key in fcols:
                got = pairs.get((s, key, a))
                if got is None:
                    continue
                cum, _, dstar, sf, _ = got[:5]
                ok = np.isfinite(cum)
                ax.plot(xp[ok], cum[ok], '-o', ms=3.2, lw=1.4,
                        color=COLOUR.get(key[1], '0.5'),
                        label='/'.join(key[:2]) if c == 0 else None)
                if key[1] == 'pretrained' and np.isfinite(dstar) and dstar < 90:
                    ax.axvline(dstar, color=COLOUR['pretrained'], ls='--', lw=1.0)
            ax.axhline(THR, color='k', ls=':', lw=1.0)
            ax.axhline(0.5, color='0.6', lw=0.7)
            ax.set_ylim(0.35, 1.0)
            ax.grid(alpha=0.25, lw=0.5)
            ax.tick_params(labelsize=8)
            ax.set_title(a.replace('_', ' '), fontsize=9)
            ax.set_xlabel('$d_{cond}$ between the two\nrecordings [calibration sd]',
                          fontsize=8)
        axes[0][0].set_ylabel(f'c-index on pairs with $d_{{cond}} \\leq x$',
                              fontsize=9)
        axes[0][0].legend(fontsize=7, loc='lower left')
        fig.suptitle(
            f'{s}: validity domain of one per-asset calibration -- how far apart '
            f'in operating space may two recordings be taken before their '
            f'severity scores stop being comparable?\n'
            f'rightmost point of each curve = all pairs = the single c_rec the '
            f'table reports; dotted line = c {THR:.2f}; dashed vertical = $d^*$ '
            f'of the pretrained arm.\n'
            f'A pair at $d_{{cond}}=0$ is two severity taps at the SAME setpoint, '
            f'which on Motor 1-4 also means the same run -- so part of any decay '
            f'is same-run advantage, not condition distance.',
            fontsize=10, y=1.05)
        fig.tight_layout()
        fo = f'{RES}/{PFX}_dcond_{s}.png'
        fig.savefig(fo, dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'  figure -> {fo}')

# ---------------------------------------------------- healthy-budget curves
# How much of its own healthy history does a machine need before the score
# works, and does the tdms checkpoint shorten that?  If the pretrained arm
# reaches the random arm's all-data number from a handful of recordings, that is
# a DATA-EFFICIENCY claim -- the foundation-model argument in the form industry
# actually cares about, since a machine at commissioning has hours of history,
# not all of it.
#
# stage='both' budgets the adaptation and the head together (the honest curve);
# stage='head' reuses the all-data checkpoint and budgets only the head.  Read
# them against each other: where the two agree, the curve is the covariance
# estimator warming up, not the encoder learning the machine.
bud = df[df['budget'] > 0]
if bud.empty:
    print('\nno budgeted runs on disk -- BUDGET=<n> sweeps the healthy-history '
          'axis; see the header of this script for BUDGET_STAGE')
else:
    # the all-data runs are the right-hand anchor of BOTH curves -- at full
    # budget "budget the adaptation too" and "budget only the head" are the same
    # run -- so they are copied into every stage rather than landing only in the
    # one whose label they happen to carry
    full = df[df['budget'] == 0]
    cur = pd.concat([bud] + [full.assign(stage=st)
                             for st in sorted(bud['stage'].unique())],
                    ignore_index=True)
    keys = ['flow_c_rec', 'maha_c_rec', 'maha_D_c_rec', 'maha_cover',
            'maha_D_cover', 'maha_auc_ho', 'flow_auc_ho']
    keys = [k for k in keys if k in cur.columns]
    print('\n=== healthy-history budget: median over motors '
          '(budget 0 = every healthy recording)')
    print(cur.groupby(['stage', 'arm', 'init', 'budget'])[keys]
          .median().to_string())
    print(cur.groupby(['stage', 'init', 'budget'])['n_rec_fit'].median()
          .to_string() if 'n_rec_fit' in cur else '')

    # ---- figure.  Deliberately narrower than the table above: one arm, two
    # inits, three metrics.  The wide version mixed the raw arm and the 'final'
    # checkpoint into the budget-0 anchor -- those exist only at budget 0, so
    # the anchor was a median over a different population than every other
    # point and read as a drop that is not there.  Pinning arm and dropping
    # 'final' is what makes the five points comparable.
    SCORER = 'maha'
    fkeys = [(f'{SCORER}_spearman_rec', r'median Spearman $\rho$'),
             (f'{SCORER}_c_rec', 'median c-index'),
             (f'{SCORER}_auc_rec', 'median AUROC')]
    fkeys = [(k, t) for k, t in fkeys if k in cur.columns]
    fig = axes = None
    fg = cur[(cur['arm'] == 'order') & (cur['ckpt'] != 'final')
             & cur['init'].isin(['pretrained', 'random'])]
    if fg.empty or not fkeys:
        print(f'  no order/{SCORER} rows to draw')
    else:
        # stage is a line style rather than a second row of panels: 'head' and
        # 'both' answer the same question at the same x, so they belong on top
        # of each other
        DASH = {'both': '-', 'head': '--'}
        # one column per machine, plus the median as the last column.  Six
        # motors differ in how much healthy history they have (20-40 files) and
        # in how hard they are, so the median alone hides whether a rising
        # curve is every motor rising or one motor carrying five flat ones.
        mots = sorted(fg['asset'].unique())
        cells = mots + ['median']
        # PM has 6 machines and reads best wide (metrics down, machines across).
        # HIL has 21, where that layout is a 55-inch strip; past 8 machines the
        # axes are transposed so the long dimension is the scrollable one and
        # the figure stays 3 panels wide.
        tall = len(cells) > 8
        nr, nc = ((len(cells), len(fkeys)) if tall
                  else (len(fkeys), len(cells)))
        fig, axes = plt.subplots(nr, nc, squeeze=False,
                                 figsize=(2.6 * nc, 2.5 * nr),
                                 sharex=True,
                                 sharey='col' if tall else 'row')
        xmax = max(fg.loc[fg['budget'] > 0, 'budget'].max(), 1) * 1.6
        for r, (k, ttl) in enumerate(fkeys):
            for c, a in enumerate(cells):
                ax = axes[c][r] if tall else axes[r][c]
                sel = fg if a == 'median' else fg[fg['asset'] == a]
                for init in ['pretrained', 'random']:
                    for st in sorted(fg['stage'].unique()):
                        g = (sel[(sel['init'] == init) & (sel['stage'] == st)]
                             .groupby('budget')[k].median().sort_index())
                        if g.empty:
                            continue
                        # budget 0 means "all of them"; drawn past the largest
                        # real budget, not at the origin where it would read as
                        # the smallest
                        xs_ = [b if b > 0 else xmax for b in g.index]
                        ax.plot(xs_, g.to_numpy(), DASH.get(st, '-') + 'o',
                                ms=3.6, lw=1.5, color=COLOUR.get(init, '0.5'),
                                label=(f'{init}' + ('' if len(DASH) == 1
                                                    else f' ({st})'))
                                if (r == 0 and c == 0) else None)
                ax.axhline(0.5 if ('auc' in k or '_c_' in k) else 0.0,
                           color='0.6', lw=0.7)
                ax.set_xscale('log')
                ax.set_xticks([2, 4, 8, 16, xmax])
                ax.set_xticklabels(['2', '4', '8', '16', 'all'], fontsize=8)
                ax.grid(alpha=0.25, lw=0.5)
                ax.tick_params(labelsize=8)
                # machine name and metric name swap between the two layouts:
                # whichever varies along a row gets the title, the other the
                # y label, so each label is written once per band either way
                mname = (a.replace('_', ' ') if a != 'median'
                         else 'median over motors')
                bold = 'bold' if a == 'median' else 'normal'
                if tall:
                    if c == 0:
                        ax.set_title(ttl, fontsize=10)
                    if r == 0:
                        ax.set_ylabel(mname, fontsize=8, fontweight=bold)
                    if c == len(cells) - 1:
                        ax.set_xlabel('healthy recordings', fontsize=8)
                else:
                    if r == 0:
                        ax.set_title(mname, fontsize=9, fontweight=bold)
                    if c == 0:
                        ax.set_ylabel(ttl, fontsize=10)
                    if r == len(fkeys) - 1:
                        ax.set_xlabel('healthy recordings', fontsize=8)
        axes[0][0].legend(fontsize=8, loc='lower right')
        fig.suptitle(
            f'how much of its own healthy history does a machine need?  '
            f'{SCORER}, order arm, per machine; rows are the three severity '
            f'metrics, "all" = every healthy recording that machine has.',
            fontsize=11, y=1.01)
        fig.tight_layout()
        fo = f'{RES}/{PFX}_budget.png'
        fig.savefig(fo, dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'  figure -> {fo}')
PY
