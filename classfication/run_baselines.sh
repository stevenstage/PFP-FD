#!/bin/bash
# usage: ./run_baselines.sh <jobfile> [n_workers=2]   - same lock-dir scheme as run_jobs.sh, runs baselines.py
cd "$(dirname "$0")"
JOBS=$1; NW=${2:-2}
LOCKS=${PFP_RUNS:-$PWD/runs}/locks_$(basename $JOBS .txt); mkdir -p $LOCKS
worker() {
  i=0
  while IFS= read -r line; do
    i=$((i+1)); [ -z "$line" ] && continue
    mkdir $LOCKS/$i 2>/dev/null || continue
    echo "$(date +%H:%M) [w$1] #$i $line"
    ok=0
    for try in 1 2 3; do   # retry: jobs sharing the GPU can die with CUDA OOM
      OMP_NUM_THREADS=8 python baselines.py $line > $LOCKS/$i/out.txt 2>&1 && { ok=1; break; }
      echo "$(date +%H:%M) [w$1] #$i attempt $try failed, retrying in 120s"; sleep 120
    done
    [ $ok = 1 ] || echo "FAILED #$i $line" >> $LOCKS/failed.txt
  done < $JOBS
}
for w in $(seq 1 $NW); do worker $w & sleep 5; done
wait
echo ALLDONE
