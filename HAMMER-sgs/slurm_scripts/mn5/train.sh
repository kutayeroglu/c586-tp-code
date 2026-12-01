#!/bin/bash
#SBATCH --job-name=hammer-train
#SBATCH --qos=acc_debug
#SBATCH --account=etur166
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j_hammer-train.out
#SBATCH --error=%j_hammer-train.err

# Train the caption cross-encoder (scripts/train_cross_encoder.py) on the DGM4 pool captions, then score and
# evaluate the test sets in the same job (PLAN.md, step 2). Submit it by running it from a login node:
#   POOL=<jobid>/semantic_blip_dgm4_pool.csv POS=<jobid>/semantic_blip_all.csv bash .../train.sh
# Settings (paths relative to hammer-sgs/results/):
#   POOL       pool captions (training data; the test negatives are taken from it too, by id)
#   POS        captions of all DGM4plus pairs, by the same captioner (test positives)
#   PILOT      optional "pos.csv neg.csv" of the pilot, for comparison with the zero-shot judge
#   TRAIN_ARGS extra options for training (split on spaces), e.g. "--epochs 5"
# Fixed inputs: results/dgm4_pristine_sampling/dgm4_pristine_ids.txt (test negatives, never trained on) and
# results/49496019/meta.csv (pool YOLO metadata; fallback images are dropped).
# Results: results/<jobid>/: model/, train_log.json, judge_{full,pilot}_{pos,neg}.csv, eval_{full,pilot}.md

set -e
SCRATCH_BASE="/gpfs/scratch/etur166/boga222803/hammer-sgs"
LOG_DIR="$SCRATCH_BASE/logs"

if [ -z "$SLURM_JOB_ID" ]; then
    SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
    GIT_COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ -n "$(git -C "$SRC_DIR" status --porcelain 2>/dev/null)" ]; then GIT_COMMIT="$GIT_COMMIT-dirty"; fi
    mkdir -p "$LOG_DIR"
    exec sbatch --chdir="$LOG_DIR" --export=ALL,SRC_DIR="$SRC_DIR",GIT_COMMIT="$GIT_COMMIT" "$@" "$0"
fi

if [ -z "$SRC_DIR" ] || [ ! -f "$SRC_DIR/scripts/train_cross_encoder.py" ]; then
    echo "SRC_DIR not set or has no scripts/train_cross_encoder.py; submit with 'bash slurm_scripts/mn5/train.sh'" >&2
    exit 1
fi

PROJECTS_BASE="/gpfs/projects/etur166/boga222803"
SIF_IMAGE="$PROJECTS_BASE/hammer-sgs.sif"
HF_CACHE="$PROJECTS_BASE/hf_cache"
RES="$PROJECTS_BASE/hammer-sgs/results"
OUT_DIR="$RES/$SLURM_JOB_ID"
RUN_DIR="$SCRATCH_BASE/$SLURM_JOB_ID"
TEST_IDS="$RES/dgm4_pristine_sampling/dgm4_pristine_ids.txt"
POOL_META="$RES/49496019/meta.csv"

echo "--- Job $SLURM_JOB_ID on $(hostname), GPU(s): $CUDA_VISIBLE_DEVICES; commit: $GIT_COMMIT ---"
echo "POOL=$POOL POS=$POS PILOT=${PILOT:-none} TRAIN_ARGS=${TRAIN_ARGS:-}"
for f in "$RES/$POOL" "$RES/$POS" "$TEST_IDS" "$POOL_META"; do
    [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
read -ra PILOT_FILES <<< "${PILOT:-}"
for f in "${PILOT_FILES[@]}"; do [ -f "$RES/$f" ] || { echo "ERROR: missing $RES/$f" >&2; exit 1; }; done

mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"
cd "$RUN_DIR"
mkdir -p results
module purge
module load singularity/4.1.5
run() {
    singularity exec --nv --bind /gpfs --env HF_HOME="$HF_CACHE" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
        "$SIF_IMAGE" "$@"
}
read -ra EXTRA <<< "${TRAIN_ARGS:-}"

echo "--- Training ---"
run python scripts/train_cross_encoder.py train --captions "$RES/$POOL" --exclude_ids "$TEST_IDS" \
    --pool_meta "$POOL_META" --out_dir results --git_commit "$GIT_COMMIT" "${EXTRA[@]}"

echo "--- Test negatives: the pool captions of the test ids ---"
run python - "$RES/$POOL" "$TEST_IDS" results/test_neg.csv <<'PYEOF'
import sys, pandas as pd
pool, ids, out = sys.argv[1:]
want = {l.strip() for l in open(ids) if l.strip()}
df = pd.read_csv(pool, dtype={"id": str}, keep_default_na=False)
df = df[df.id.isin(want)]
assert len(df) == len(want), f"{len(want) - len(df)} test ids missing from the pool captions"
df.to_csv(out, index=False); print(f"{len(df)} test negatives -> {out}")
PYEOF

echo "--- Scoring and evaluation ---"
M=results/model
LABEL=(--name "cross-encoder p" --prompt_label "–")
run python scripts/train_cross_encoder.py score --model_dir $M --csv "$RES/$POS" --out_csv results/judge_full_pos.csv
run python scripts/train_cross_encoder.py score --model_dir $M --csv results/test_neg.csv --out_csv results/judge_full_neg.csv --swap_shuffles 3
run python scripts/eval_judge.py --pos results/judge_full_pos.csv --neg results/judge_full_neg.csv --out results/eval_full.md "${LABEL[@]}"
if [ "${#PILOT_FILES[@]}" = 2 ]; then
    run python scripts/train_cross_encoder.py score --model_dir $M --csv "$RES/${PILOT_FILES[0]}" --out_csv results/judge_pilot_pos.csv
    run python scripts/train_cross_encoder.py score --model_dir $M --csv "$RES/${PILOT_FILES[1]}" --out_csv results/judge_pilot_neg.csv --swap_shuffles 3
    run python scripts/eval_judge.py --pos results/judge_pilot_pos.csv --neg results/judge_pilot_neg.csv --calib --out results/eval_pilot.md "${LABEL[@]}"
fi
rm -f results/test_neg.csv   # a subset of the pool CSV; recreated from the ids when needed

mkdir -p "$OUT_DIR"
cp -r results/. "$OUT_DIR/"
echo "--- Results copied to $OUT_DIR ---"
cd "$SCRATCH_BASE"
rm -rf "$RUN_DIR"
echo "--- Job finished; removed $RUN_DIR ---"
