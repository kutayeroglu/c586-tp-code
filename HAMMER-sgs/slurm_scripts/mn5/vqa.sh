#!/bin/bash
#SBATCH --job-name=hammer-vqa
#SBATCH --qos=acc_debug
#SBATCH --account=etur166
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j_hammer-vqa.out
#SBATCH --error=%j_hammer-vqa.err

# BLIP2 yes/no consistency question on full images (scripts/vqa_consistency.py), on DGM4plus (positives)
# and DGM4 pristine (negatives). Submit it by running it (not with sbatch) from a login node:
#   IDS_TAG=pilot bash <path to>/HAMMER-sgs/slurm_scripts/mn5/vqa.sh [extra sbatch options]
# Settings: IDS_TAG (optional; ids in hammer-sgs/ids/<dataset>_<IDS_TAG>.txt), VQA_ARGS (extra options,
# split on spaces; prompts with spaces can't be passed this way, the script's defaults are used).
# Results: /gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/vqa_{all,dgm4_pristine}.csv (+ .json)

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

if [ -z "$SRC_DIR" ] || [ ! -f "$SRC_DIR/scripts/vqa_consistency.py" ]; then
    echo "SRC_DIR not set or has no scripts/vqa_consistency.py; submit with 'bash slurm_scripts/mn5/vqa.sh'" >&2
    exit 1
fi

PROJECTS_BASE="/gpfs/projects/etur166/boga222803"
SIF_IMAGE="$PROJECTS_BASE/hammer-sgs.sif"
HF_CACHE="$PROJECTS_BASE/hf_cache"
IDS_BASE="$PROJECTS_BASE/hammer-sgs/ids"
OUT_DIR="$PROJECTS_BASE/hammer-sgs/results/$SLURM_JOB_ID"
RUN_DIR="$SCRATCH_BASE/$SLURM_JOB_ID"
IDS_TAG="${IDS_TAG:-}"

echo "--- Job $SLURM_JOB_ID on $(hostname), GPU(s): $CUDA_VISIBLE_DEVICES; ids: ${IDS_TAG:-all}; commit: $GIT_COMMIT ---"
mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"
cd "$RUN_DIR"
mkdir -p results

module purge
module load singularity/4.1.5
run() {
    singularity exec --nv --bind /gpfs --bind "$TMPDIR" \
        --env HF_HOME="$HF_CACHE" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
        "$SIF_IMAGE" "$@"
}
read -ra EXTRA <<< "${VQA_ARGS:-}"
ids_args() { if [ -n "$IDS_TAG" ]; then echo "--ids_file $IDS_BASE/${1}_$IDS_TAG.txt"; fi; }

# DGM4plus: train, val, test in that order (first record of a shared id wins, as for the crops)
D="$TMPDIR/dgm4plus"; mkdir -p "$D"
tar -xf "$PROJECTS_BASE/datasets/dgm4plus.tar" -C "$D"
# shellcheck disable=SC2046
run python scripts/vqa_consistency.py --data "$D/train/train.json" "$D/val/val.json" "$D/test/test_public.json" \
    --img_root "$D/train/images" "$D/val/images" "$D/test/images" $(ids_args all) \
    --out_csv results/vqa_all.csv --git_commit "$GIT_COMMIT" "${EXTRA[@]}"

# DGM4 pristine
tar -xf "$PROJECTS_BASE/datasets/dgm4_pristine.tar" -C "$TMPDIR"
# shellcheck disable=SC2046
run python scripts/vqa_consistency.py --data "$TMPDIR/dgm4_pristine/dgm4_pristine.json" \
    --img_root "$TMPDIR/dgm4_pristine/images" $(ids_args dgm4_pristine) \
    --out_csv results/vqa_dgm4_pristine.csv --git_commit "$GIT_COMMIT" "${EXTRA[@]}"

mkdir -p "$OUT_DIR"
cp -r results/. "$OUT_DIR/"
echo "--- Results copied to $OUT_DIR ---"
cd "$SCRATCH_BASE"
rm -rf "$RUN_DIR"
echo "--- Job finished; removed $RUN_DIR ---"
