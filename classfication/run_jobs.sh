#!/bin/bash
# usage: ./run_jobs.sh <jobfile> [n_workers=2]
# jobfile: one line per job = arguments to main.py. Lines are claimed with lock dirs, so the
# script can be re-run after an interruption: finished/claimed lines are skipped
# (delete locks_<jobfile>/<line_no> to force a rerun of one line).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=8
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
      python main.py $line > $LOCKS/$i/out.txt 2>&1 && { ok=1; break; }
      echo "$(date +%H:%M) [w$1] #$i attempt $try failed, retrying in 120s"; sleep 120
    done
    [ $ok = 1 ] || echo "FAILED #$i $line" >> $LOCKS/failed.txt
  done < $JOBS
}
for w in $(seq 1 $NW); do worker $w & sleep 5; done
wait
echo ALLDONE
