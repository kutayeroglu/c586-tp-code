#!/bin/bash
#SBATCH --job-name=hammer-judge
#SBATCH --qos=acc_debug
#SBATCH --account=etur166
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j_hammer-judge.out
#SBATCH --error=%j_hammer-judge.err

# FlanT5 yes/no judge on existing FG/BG caption CSVs (scripts/llm_judge.py), instead of SGS's cosine.
# Submit it by running it (not with sbatch) from a login node:
#   bash <path to>/HAMMER-sgs/slurm_scripts/mn5/judge.sh [extra sbatch options]
# INPUTS: space-separated name:csv:swaps, csv relative to hammer-sgs/results/; default = the feasibility
#   check (full C0 sets and the pilot's clean C0, C2, C2f captions; 3 swap shuffles for each negative set).
# JUDGE_ARGS: extra options for llm_judge.py (split on spaces).
# Results: /gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/judge_<name>.csv (+ .json)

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

if [ -z "$SRC_DIR" ] || [ ! -f "$SRC_DIR/scripts/llm_judge.py" ]; then
    echo "SRC_DIR not set or has no scripts/llm_judge.py; submit with 'bash slurm_scripts/mn5/judge.sh'" >&2
    exit 1
fi

PROJECTS_BASE="/gpfs/projects/etur166/boga222803"
SIF_IMAGE="$PROJECTS_BASE/hammer-sgs.sif"
HF_CACHE="$PROJECTS_BASE/hf_cache"
RES="$PROJECTS_BASE/hammer-sgs/results"
OUT_DIR="$RES/$SLURM_JOB_ID"
RUN_DIR="$SCRATCH_BASE/$SLURM_JOB_ID"
INPUTS="${INPUTS:-C0full_pos:49469599/semantic_blip_all.csv:0 C0full_neg:49539350/semantic_blip_dgm4_pristine.csv:3 \
C0pilot_pos:49537183/all/clean.csv:0 C0pilot_neg:49537183/dgm4_pristine/clean.csv:3 \
C2pilot_pos:49537808/all/clean.csv:0 C2pilot_neg:49537808/dgm4_pristine/clean.csv:3 \
C2fpilot_pos:49538280/all/clean.csv:0 C2fpilot_neg:49538280/dgm4_pristine/clean.csv:3}"

echo "--- Job $SLURM_JOB_ID on $(hostname), GPU(s): $CUDA_VISIBLE_DEVICES; commit: $GIT_COMMIT ---"
for item in $INPUTS; do   # check every input before starting
    csv="${item#*:}"; csv="${csv%:*}"
    [ -f "$RES/$csv" ] || { echo "ERROR: missing $RES/$csv" >&2; exit 1; }
done

mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"
cd "$RUN_DIR"
mkdir -p results
module purge
module load singularity/4.1.5
read -ra EXTRA <<< "${JUDGE_ARGS:-}"
for item in $INPUTS; do
    name="${item%%:*}"; rest="${item#*:}"; csv="${rest%:*}"; swaps="${rest##*:}"
    echo "--- $name: $csv (swaps: $swaps) ---"
    singularity exec --nv --bind /gpfs --env HF_HOME="$HF_CACHE" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
        "$SIF_IMAGE" python scripts/llm_judge.py "$RES/$csv" --out_csv "results/judge_$name.csv" \
        --swap_shuffles "$swaps" --git_commit "$GIT_COMMIT" "${EXTRA[@]}"
done

mkdir -p "$OUT_DIR"
cp -r results/. "$OUT_DIR/"
echo "--- Results copied to $OUT_DIR ---"
cd "$SCRATCH_BASE"
rm -rf "$RUN_DIR"
echo "--- Job finished; removed $RUN_DIR ---"
