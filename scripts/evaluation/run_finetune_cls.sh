#!/bin/bash -l
#SBATCH --job-name=methyllama-finetune-cls
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00

#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# SLURM partition is site-specific: add one if your cluster requires it.
# Resources used for the manuscript run (authors' cluster): --gres=gpu:l40s:1

# ─────────────────────────────────────────────────────────────────────────────
# MethylLlama fine-tuned CLS extraction and representation analysis.
# Uses the same data, tokenizer and genomic rank as run_full_analysis.sh, so the
# pretrained and fine-tuned representations cover the same samples and CpGs; only
# the encoder weights differ (fine-tuned fold 4, test MedAE 3.144 years).
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

REPO="${METHYLLAMA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO}/configs/paths.sh" || { echo "ERROR: create configs/paths.sh from configs/paths.example.sh and run from the repository root"; exit 1; }
cd "${REPO}"
methyllama_env   # environment setup, defined in configs/paths.sh
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# released fold-4 checkpoint (scripts/download_checkpoint.sh); set CKPT to use your own run
CKPT="${CKPT:-${REPO}/checkpoints/finetuned_age/fold4.ckpt}"
DATA="${DATA:-${METHYLLAMA_DATA}/data_methyl_21k_h5ad/altumage_21k_3way.h5ad}"
TOKENIZER="${REPO}/tokenizer"
GENOMIC_RANK="${REPO}/resources/cpg_genomic_rank_finetune.npy"
OUTDIR="${REPO}/results/finetuned_cls"

echo "============================================================"
echo " MethylLlama fine-tuned CLS analysis | job ${SLURM_JOB_ID:-local} | $(date)"
echo " Checkpoint : ${CKPT}"
echo " Data       : ${DATA}"
echo " Genomic rank: ${GENOMIC_RANK}"
echo " Outdir     : ${OUTDIR}"
echo "============================================================"

[ -f "${CKPT}" ] || { echo "ERROR: checkpoint not found: ${CKPT}"; exit 1; }
[ -f "${GENOMIC_RANK}" ] || { echo "ERROR: genomic rank not found: ${GENOMIC_RANK}"; exit 1; }

python scripts/evaluation/extract_finetune_cls.py \
    --checkpoint   "${CKPT}" \
    --data         "${DATA}" \
    --tokenizer    "${TOKENIZER}" \
    --genomic_rank "${GENOMIC_RANK}" \
    --outdir       "${OUTDIR}" \
    --batch_size   32 \
    --age_col      age \
    --label_cols   tissue_type sex dataset \
    --split_col    split

echo "============================================================"
echo " DONE: $(date) — outputs in ${OUTDIR}/"
echo "============================================================"
