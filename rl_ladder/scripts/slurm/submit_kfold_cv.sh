#!/usr/bin/env bash
# Session-interleaved 5-fold CV of the primary 18-model protocol (training-only fits).
# Full-data fits/BIC/BMS are NOT rerun; they stay in main_ladder_v023.
# Usage: scripts/slurm/submit_kfold_cv.sh {smoke|old|new} [submit.sh options]
set -eo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
mode="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    smoke) exp=smoke_main_ladder_kfold; chunk=6; maxrun=6; walltime=01:00:00 ;;
    old)   exp=main_ladder_kfold;       chunk=2; maxrun=40; walltime=03:00:00 ;;
    new)   exp=main_new_mice_kfold;     chunk=2; maxrun=40; walltime=03:00:00 ;;
    *) echo "Usage: scripts/slurm/submit_kfold_cv.sh {smoke|old|new} [submit.sh options]"; exit 1 ;;
esac
exec bash "$HERE/scripts/slurm/submit.sh" "$exp" \
    --chunk "$chunk" --max-running "$maxrun" --time "$walltime" --mem 2G "$@"
