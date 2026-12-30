#!/usr/bin/env bash
# Run the experiments on one dataset and collect everything in one folder.
#
#   bash oracle/run_experiments.sh <dataset-name> smoke   # ~minutes: short stream, 1 repeat
#   bash oracle/run_experiments.sh <dataset-name> full    # the real runs (hours)
#
# Start it inside tmux so it survives SSH disconnects:
#   tmux new -s exp      (detach: Ctrl+b then d;  re-attach: tmux attach -t exp)
#
# Output: runs/<dataset>_<mode>_<UTC time>/  and the same folder packed as
#         runs/<dataset>_<mode>_<UTC time>.tar.gz  (copy this one back home)
#   run_info.txt      machine, git commit, settings, package versions
#   manifest.json     dataset description (if any), tiers_config.json, bench.json
#   estimate.txt      expected time / object-storage requests
#   expN_log.txt      full console output of each experiment
#   exp5_queries/     every query of every Exp 5 run
#   *.csv             per-query and summary results
#   status.txt        exit code of each experiment
#
# Settings you can change (environment variables, before the command):
#   EXPS="1 2 3 4 5"            which experiments
#   QUERIES_PER_PHASE=1750      queries before the first popularity shift and after each one (smoke: 600)
#   SHIFTS=rotate               popularity shifts; SHIFTS=rotate,swap,gradual for three (kinds: see common.py)
#   REPEATS=3  RAM_FRACS=0.05,0.10,0.20,0.40  POLICIES=adaptive,static,lru   (Exp 5)
#   HOLD_DEMOTIONS=1            Exp 5 adaptive: nothing goes to object storage until the refine move (0 = old behaviour)
#   FULL_S3_MAX_QUERIES=1000    Exp 2B runs Full object storage on this many queries (0 = all)
#   ALLOW_OVER_BUDGET=1         allow going over the 50,000 free object-storage requests/month
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
use_dataset "${1:-}"
MODE="${2:-full}"

case "$MODE" in
  smoke)
    export QUERIES_PER_PHASE="${QUERIES_PER_PHASE:-600}"
    export REPEATS="${REPEATS:-1}"
    export RAM_FRACS="${RAM_FRACS:-0.20}"
    export FULL_S3_MAX_QUERIES="${FULL_S3_MAX_QUERIES:-100}"
    ;;
  full)
    export QUERIES_PER_PHASE="${QUERIES_PER_PHASE:-1750}"
    export REPEATS="${REPEATS:-3}"
    export RAM_FRACS="${RAM_FRACS:-0.05,0.10,0.20,0.40}"
    export FULL_S3_MAX_QUERIES="${FULL_S3_MAX_QUERIES:-1000}"
    ;;
  *) echo "mode must be smoke or full"; exit 1 ;;
esac
export EXPS="${EXPS:-1 2 3 4 5}"
export SHIFTS="${SHIFTS:-rotate}"
export HOLD_DEMOTIONS="${HOLD_DEMOTIONS:-1}"
export POLICIES="${POLICIES:-adaptive,static,lru}"

RUN="${DATASET}_${MODE}_$(date -u +%Y%m%d-%H%M%S)"
export RESULTS_DIR="$REPO/runs/$RUN"
mkdir -p "$RESULTS_DIR"
echo "Run folder: $RESULTS_DIR"

{
  echo "run: $RUN"; echo "started (UTC): $(date -u)"
  echo "git: $(git rev-parse --abbrev-ref HEAD 2>/dev/null) $(git rev-parse HEAD 2>/dev/null)"
  echo "uncommitted changes:"; git status --short 2>/dev/null | sed 's/^/  /'
  echo; echo "settings:"
  for v in DATASET WORKSPACE TIERS_PROFILE S3_PREFIX OCI_REGION OCI_BUCKET QUERIES_PER_PHASE SHIFTS HOLD_DEMOTIONS REPEATS RAM_FRACS POLICIES \
           FULL_S3_MAX_QUERIES EXPS NPROBE RESIDENT_RAM PARALLEL_FETCH RAM_FILE_COPY SYNC_WRITES STREAM_SEED NEW_STREAM_PER_REPEAT LEGACY_PRICES ALLOW_OVER_BUDGET; do
      echo "  $v=${!v:-}"
  done
  echo; echo "machine:"; uname -a; nproc; lscpu | grep -E 'Model name|Architecture|^CPU\(s\)' ; free -h
  echo; findmnt -no TARGET,SOURCE,FSTYPE,SIZE /mnt/ram /mnt/blockvol / 2>/dev/null
  echo; df -h / /mnt/blockvol 2>/dev/null
  echo; echo "python: $(python --version 2>&1)"; pip freeze 2>/dev/null | grep -iE '^(numpy|pandas|boto3|botocore)=='
} > "$RESULTS_DIR/run_info.txt" 2>&1
cp tiers_config.json "$RESULTS_DIR/"
for f in manifest.json bench.json; do [ -f "$WORKSPACE/$f" ] && cp "$WORKSPACE/$f" "$RESULTS_DIR/"; done

echo "=== Estimate ==="
python oracle/estimate_run.py 2>&1 | tee "$RESULTS_DIR/estimate.txt"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "Stopped before running anything (see the estimate above). Run folder kept: $RESULTS_DIR"
    exit 2
fi

declare -A SCRIPT=( [1]=exp1_full_ram.py [2]=exp2_static_tiers.py [3]=exp3_static_tiering.py
                    [4]=exp4_adaptive_tiering.py [5]=exp5_cost_aware_sweep.py )
for e in $EXPS; do
    s="${SCRIPT[$e]:-}"
    [ -n "$s" ] || { echo "unknown experiment $e"; continue; }
    echo; echo "=== Experiment $e ($s) started $(date -u +%H:%M:%S) UTC ==="
    python "$s" 2>&1 | tee "$RESULTS_DIR/exp${e}_log.txt"
    code="${PIPESTATUS[0]}"
    echo "exp$e $s exit=$code finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$RESULTS_DIR/status.txt"
    [ "$code" -eq 0 ] || echo "!!! Experiment $e failed (exit $code); continuing with the next one. See exp${e}_log.txt"
done
echo "finished (UTC): $(date -u)" >> "$RESULTS_DIR/run_info.txt"

tar -czf "$REPO/runs/$RUN.tar.gz" -C "$REPO/runs" "$RUN"
echo
echo "=== Done ==="
cat "$RESULTS_DIR/status.txt"
echo "Results: $RESULTS_DIR"
echo "Packed:  $REPO/runs/$RUN.tar.gz"
echo "Copy it to your computer (run this ON YOUR COMPUTER, not on the VM):"
echo "  scp -i <path-to-your-private-key> ubuntu@<VM-public-IP>:~/zipf-rag-tiers/runs/$RUN.tar.gz ."
