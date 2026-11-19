#!/usr/bin/env bash
# The real-data replay study on one machine, start to finish (see scripts/lab/README.md).
#
#   source .venv/bin/activate
#   SPLIT=validation bash scripts/lab/run_replay.sh   # the dry run on the development split
#   SPLIT=test bash scripts/lab/run_replay.sh         # the pre-registered test run, once
#
# 1. data: fetch the Binance bars (skips files already present and verified) and bin them;
# 2. bring-up check: the batched engine against the numpy reference on real windows;
# 3. the experiments of docs/prereg/real_data_replay.md, section 5, with the batched engine
#    on DEVICE (default cuda; cpu works too, a few minutes per experiment), and reports;
# 4. the data diagnostics of the split (R3a);
# 5. one archive with the tables and reports to bring back.
#
# The test run refuses to start from a tree with changes, so every result records a clean
# commit, and it reads the P3b reference frozen in the pre-registration.
set -euo pipefail
cd "$(dirname "$0")/../.."

SPLIT="${SPLIT:-validation}"
DEVICE="${DEVICE:-cuda}"
INCLUDE_EPISODES="${INCLUDE_EPISODES:-0}"
case "$SPLIT" in
  validation) OUT="${OUT:-results/real/validation}" ;;
  test) OUT="${OUT:-results/real}" ;;
  *) echo "SPLIT must be validation or test" >&2; exit 2 ;;
esac
# The validation value of P3b (TWAP's sd of IS over the model's), frozen in
# docs/prereg/real_data_replay.md (section 6) before the test split is scored.
P3B_REFERENCE="${P3B_REFERENCE:-1.072}"

if [ "$SPLIT" = test ]; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "refusing the test run: the working tree has changes (results must record a clean commit)"
    git status --short
    exit 1
  fi
  if [ -z "$P3B_REFERENCE" ]; then
    echo "refusing the test run: P3B_REFERENCE is not set (see the pre-registration, section 6)"
    exit 1
  fi
fi

mkdir -p results/lab_logs "$OUT"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/lab_logs/replay_${SPLIT}_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1
echo "== replay, $SPLIT split, on $(hostname), $(date), commit $(git rev-parse --short HEAD), device $DEVICE"
export PYTHONUNBUFFERED=1
RLX="python -m rl_execution.cli"
R1="e1 e1b_5m e1t_C"
E2="e2_ic050 e2_ic100 e2t_ic050 e2t_ic100"
REPLAY=(--split "$SPLIT" --engine batched --device "$DEVICE")

echo "== 1/5 data"
$RLX fetch-data
$RLX build-data
grep -o '"bins_sha256": "[0-9a-f]*"' data/processed/binance_um/manifest.json

echo "== 2/5 bring-up check (batched engine vs the numpy reference)"
python scripts/lab/check_replay.py --device "$DEVICE" --no-timing

echo "== 3/5 experiments"
run() {  # name, report arguments (one string), then rlx replay arguments
  local name=$1 report=$2; shift 2
  if [ -f "$OUT/$name/REPORT.md" ]; then echo "   skip $name (done)"; return; fi
  echo "-- $name $(date +%H:%M:%S)"
  $RLX replay "${REPLAY[@]}" --out "$OUT/$name" "$@"
  # shellcheck disable=SC2086
  $RLX replay-report --results "$OUT/$name" $report
}
p3b=""
if [ "$SPLIT" = test ]; then p3b="--p3b-reference $P3B_REFERENCE"; fi
run r1 "$p3b" --experiment $R1
run r1_raw "" --experiment $R1 --mode raw
run r2 "" --experiment e3 --mode raw --seasonal --liquidity default
run r3b_shuffled "" --experiment $E2 --baselines TWAP AlmgrenChriss SignalRule --imbalance shuffled
run r3b "--paired-with $OUT/r3b_shuffled" --experiment $E2 --baselines TWAP AlmgrenChriss SignalRule
run r4_x0.5 "" --experiment e1t_C --impact-mult 0.5
run r4_x2 "" --experiment e1t_C --impact-mult 2
if [ "$SPLIT" = validation ]; then
  # placebo F3a (F3b is r3b_shuffled) and a repeat run that must give identical files
  run f3a_path_shuffled "" --experiment $R1 --path shuffled
  run r4_x2_repeat "" --experiment e1t_C --impact-mult 2
  python - "$OUT/r4_x2" "$OUT/r4_x2_repeat" <<'PY'
import sys
import pandas as pd
a, b = sys.argv[1], sys.argv[2]
same = pd.read_parquet(f"{a}/episodes.parquet").equals(pd.read_parquet(f"{b}/episodes.parquet"))
for name in ("schedules.csv", "summary.csv", "comparison.csv", "per_seed.csv"):
    same &= open(f"{a}/{name}", "rb").read() == open(f"{b}/{name}", "rb").read()
print("repeat run identical:", same)
sys.exit(0 if same else 1)
PY
fi

echo "== 4/5 data diagnostics (R3a)"
$RLX data-report --split "$SPLIT" --out "$OUT/diagnostics_$SPLIT"

echo "== 5/5 archive"
items=("$LOG" data/processed/binance_um/manifest.json data/processed/binance_um/QUALITY.md)
while IFS= read -r -d '' f; do items+=("$f"); done < <(
  if [ "$INCLUDE_EPISODES" = 1 ]; then
    find "$OUT" -type f -print0
  else
    find "$OUT" -type f ! -name episodes.parquet -print0
  fi
)
archive="lab_results_$(hostname)_${STAMP}_replay_${SPLIT}.tar.gz"
tar czf "$archive" "${items[@]}"
echo "Wrote $archive ($(du -h "$archive" | cut -f1))"
echo "== done; log: $LOG"
