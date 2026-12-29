# Reproducing the manuscript

There are two levels:

1. **Numbers from the stored results.** `tutorials/reproduce_paper_results.ipynb` recomputes the
   numbers of Table 1, Figs. 2–6, Supplementary Figs. S1–S4 and S6–S8, Supplementary Tables S1–S3,
   Supplementary Notes 1–2 and the data-structure counts of the Methods from `results/`, and
   compares each with the value printed in the manuscript (403 values, all reproduced in the pinned
   environment of `requirements-lock.txt`; with other numpy or scikit-learn versions a few balanced
   accuracies of the frozen probes can differ in the third decimal). No GPU, no data download, a few
   minutes on a laptop CPU.
2. **Result files from the public data.** The scripts below regenerate `results/`. They need the
   data listed in the main README and, for pretraining, fine-tuning and embedding extraction, a GPU
   cluster.

## Setup

Copy `configs/paths.example.sh` to `configs/paths.sh`, set the data directory and the environment
setup for your system, and run every script from the repository root. The shell and SLURM scripts
source `configs/paths.sh` themselves; before running a Python script directly, load it in your shell:

```bash
source configs/paths.sh && methyllama_env
```

Without it the Python scripts fall back to `data/` and `data/methylgpt/` and stop at the first
missing file. The SLURM scripts record the resources of the original runs in a comment; set a
partition if your cluster needs one. `docs/PROVENANCE.md` maps the script, run and folder names used
here to those of the original runs (SLURM job ids and W&B runs).

**Re-running writes into `results/`.** Several steps below write to `results/` by default and replace
the shipped files. `results/` is tracked by git: `git diff --stat results/` shows what a re-run changed,
and `git checkout -- results/` restores the shipped files.

## Input data

The scripts read these files from `METHYLLAMA_DATA` (layout in `configs/paths.example.sh`):

| File | Content | Used by |
|---|---|---|
| `data_methyl_pretrain_type3_h5ad/methylgpt_pretrain_type3.h5ad`, `probe_ids_type3_pretrain.csv` | the MethylGPT pretraining matrix (169,120 profiles × 49,156 CpGs, β values) and its CpG list | pretraining, held-out evaluations, CNS |
| `data_methyl_21k_h5ad/altumage_21k_3way.h5ad` | the AltumAge collection (10,988 profiles × 21,368 CpGs); `obs` holds `age`, `tissue_type`, `dataset`, `split` (`train`/`valid`/`test`) | age benchmark, frozen probes |
| `manifests/HM450.hg38.manifest.tsv` | Illumina 450K manifest, hg38 | genomic rank |
| `pretrain_metadata.csv.gz` | study, tissue, sex, age and individual annotations of the pretraining corpus | data-structure audit, hard negatives |

`tutorials/data/methylllama_demo_500samples.h5ad` has the same structure as the downstream file. The
partitions used in the manuscript are shipped as identifiers: `results/splits/downstream_age_splits.csv`
(test set and fold of each downstream profile) and `results/splits/pretraining_heldout_ids.csv`.

All four come from the data released with MethylGPT (links in the
[MethylGPT README at tag `methylgpt-original-2026-03-05`](https://github.com/albert-ying/MethylGPT/tree/methylgpt-original-2026-03-05),
`data/README.md` and `tutorials/`):

- **Pretraining matrix**: the preprocessed type3 data set (`processed_type3_parquet_shuffled.tar.gz`) and its
  CpG list (`probe_ids_type3.csv`), from EWAS Data Hub and ClockBase profiles.
- **AltumAge collection**: the AltumAge data of MethylGPT's age fine-tuning tutorial
  (`tutorials/finetuning_age_prediction/download_files.sh`); originally de Lima Camillo et al. (2022).
- **Pretraining annotations**: the GEO annotations distributed with MethylGPT (from ClockBase; MethylGPT's
  `tutorials/get_embeddings/compiled_metadata.csv.gz` has the same fields), with the GEO series of each
  profile added as `dataset`.

The parquet files were converted to AnnData (`.h5ad`, profiles × CpGs) with the layout above. The age
benchmark pools the training and validation profiles of the AltumAge file into five folds; the test set and
folds used in the manuscript are shipped in `results/splits/downstream_age_splits.csv`.

The MethylGPT comparison and the MethylGPT embeddings of the CNS analysis also need the released
256-dimensional MethylGPT checkpoint (listed as *methylGPT-large* in the
[MethylGPT README](https://github.com/albert-ying/MethylGPT/tree/methylgpt-original-2026-03-05#pretrained-models),
[download folder](https://drive.google.com/drive/folders/1lt8SF9MvoytPN3DeaxIss_ED9zNpf_Le)), saved as
`pretrained/methylgpt/medium-best_model_epoch6.pt`, and MethylGPT's CpG list
`probe_ids_type3.csv` (same README) in `METHYLGPT_DATA/cpg_ids/`.

## Pretraining

| Step | Script | Output |
|---|---|---|
| Genomic rank of the CpG panel | `scripts/data/sort_probes_genomic.sh`, `scripts/data/create_finetune_genomic_rank.py` | `resources/` (shipped; regenerating overwrites them) |
| Pretraining | `scripts/pretrain/pretrain_methyllama.sh` | `outputs/pretrain-llama-wced/` |

## Data partitions and audit

| Step | Script | Output |
|---|---|---|
| Duplicates and k-fold splits | `scripts/data/analyze_full_dataset.py`, then `scripts/data/create_kfold_splits.py` | `dataset_fingerprint_outputs/duplicate_pairs.csv` (read by fine-tuning, test predictions and ElasticNetCV, which stop if it is missing), `outputs/kfold_splits/` |
| Data-structure audit (Methods, Discussion) | `scripts/data/pretrain_overlap_by_id.py`, then `data_structure_audit.py`; `downstream_integrity_check.py`, `tcga_same_participant_check.py`, `pretrain_heldout_duplicates.py` | `outputs/data_audit/` (copies in `results/data_audit/`) |

## Age benchmark (Table 1, Fig. 4, Supplementary Table S1, Supplementary Fig. S4)

| Step | Script | Output |
|---|---|---|
| Fine-tuning, five folds | `scripts/finetune/launch_kfold.sh` (→ `finetune_kfold.sh`), `testeval_kfold.sh` | `outputs/finetune-llama-small/` |
| Random-initialisation control | `scripts/finetune/finetune_random_init.sh`, `testeval_random_init.sh` | `outputs/finetune-llama-small/methyllama-random-init-fold0-*` |
| Training histories (Supplementary Fig. S4b) | `scripts/finetune/kfold_full_history_analysis.py` (reads the authors' W&B runs; its CSV outputs are shipped in `results/age_benchmark/`) | `kfold_full_history_analysis/` |
| Per-sample test predictions | `scripts/finetune/run_kfold_test_predictions.sh`, `validate_kfold_test_predictions.py` | `outputs/bootstrap_predictions/` |
| ElasticNetCV | `scripts/baselines/elasticnet_age.sh` | `outputs/baselines/` |
| MethylGPT fine-tuning and test predictions | `scripts/methylgpt/` (see its README) | `outputs/bootstrap_predictions/methylgpt/` |
| Paired bootstrap against MethylGPT | `scripts/evaluation/paired_bootstrap_comparison.py`, `age_restricted_paired_bootstrap.py` | `outputs/bootstrap_predictions/` (copies in `results/age_benchmark/`) |
| Paired bootstrap against ElasticNetCV | `scripts/evaluation/paired_bootstrap_vs_elasticnet.py` | `results/age_benchmark/` |
| Sensitivity: shared individuals, study clusters, per-study MAE, pretraining exposure | `scripts/evaluation/paired_bootstrap_grouped_sensitivity.py`, `paired_bootstrap_by_exposure.py` | `results/data_audit/` |

The MethylGPT comparison fine-tunes the released MethylGPT checkpoint (encoder and age head
trained) with MethylGPT's fine-tuning code on the same samples and folds (`scripts/methylgpt/`);
`scripts/evaluation/paired_bootstrap_comparison.py` refuses to run unless both models predict the
same 2,149 test profiles with identical ages, and `scripts/methylgpt/validate_kfold_predictions.py`
checks the MethylGPT fold files.

## Representations (Figs. 2–3, Supplementary Figs. S1–S3)

| Step | Script | Output |
|---|---|---|
| Frozen representations: probes, geometry, UMAP, CpG-embedding locality, 50 % subsets | `scripts/evaluation/run_full_analysis.sh` | `results/pretrained_cls/` |
| Probe CIs, within-tissue study structure | `scripts/evaluation/probe_cis.py`, `within_tissue_study_structure.py` | `results/pretrained_cls/` |
| Leave-one-study-out age probe | `scripts/evaluation/leave_one_dataset_out_probe.py --exclude_study E-GEOD-56105`; sensitivity: `frozen_probe_sensitivity.py` | `results/pretrained_cls/`, `results/data_audit/` |
| Fine-tuned representations | `scripts/evaluation/run_finetune_cls.sh`, `visualize_cls.py --dir results/finetuned_cls` | `results/finetuned_cls/` |
| Withheld-CpG reconstruction, all 16,912 held-out profiles | `scripts/evaluation/run_reconstruction_withheld.sh` (→ `reconstruction_withheld_eval.py`, `reconstruction_paired_bootstrap.py`) | `results/pretrained_cls/reconstruction_withheld/` |
| Cross-view consistency (held-out) | `scripts/evaluation/run_view_consistency_heldout_full.sh`, then `view_consistency_heldout_full.py --merge` | `results/pretrained_cls/view_consistency_heldout_full/` |
| Hard-negative retrieval (held-out) | `scripts/evaluation/hard_negative_heldout.py` (reads the view embeddings of the previous step) | `results/pretrained_cls/hard_negative_heldout/` |

## CNS tumour classification (Figs. 5–6, Supplementary Figs. S5–S8, Supplementary Table S3)

Dataset, frozen embeddings of both models, complete and incomplete input, and the external cohort:
the steps are in [`scripts/cns/README.md`](../scripts/cns/README.md). Output `outputs/cns/`, copies in
`results/cns/`. The labels of the external cohort are read from an `.xlsx` supplement, which needs
`openpyxl` (in the `analysis` extra; `pip install openpyxl` on top of `requirements-lock.txt`).

## Pilots (Supplementary Notes 1–2)

| Step | Script | Output |
|---|---|---|
| Genomic-rank versus sequential positions | `scripts/rope_pilot/` | `outputs/ablation_rope/` (copies in `results/rope_pilot/`) |
| Contrastive weight | `objective_pilot/` (steps in [its README](../objective_pilot/README.md)) | `outputs/objective_pilot/` (copies in `results/objective_pilot/`) |

## Figures

The data figures are drawn from `results/` alone (no GPU, no data). Each script writes PDF, PNG and
SVG under the file name used in the manuscript sources, plus a provenance JSON with the plotted
values, into `figures/paper/`.

| Figure | Script | Output |
|---|---|---|
| Fig. 1 (schematic) | not scripted here | `docs/images/fig1_methylllama_overview.{pdf,png}` |
| Fig. 2 | `scripts/figures/fig2_retrieval_reconstruction.py` | `fig2_retrieval_reconstruction` |
| Fig. 3 | `scripts/figures/fig3_representation.py` | `fig3_representation` |
| Fig. 4 and Supplementary Fig. S4 | `scripts/figures/fig4_age_benchmark.py` | `fig4_age_benchmark`, `figS5_age_benchmark` |
| Supplementary Fig. S1 | `scripts/figures/figS_crossview.py` | `figS2_crossview` |
| Supplementary Fig. S2 | `scripts/figures/figS_panel_independence.py` | `figS_panel_independence` |
| Supplementary Fig. S3 | `scripts/figures/figS_finetuning_effect.py` | `figS_finetuning_effect` |
| Figs. 5–6, Supplementary Figs. S5–S8 | `scripts/cns/fig_cns_*.py` (from the outputs of the CNS pipeline, [`scripts/cns/README.md`](../scripts/cns/README.md) step 13) | plotted values in `results/cns/figure_data/` |

Output names follow the figure files of the manuscript source, so some differ from the figure numbers
(for example `figS5_age_benchmark` is Supplementary Fig. S4).

## Encoding check

On the first 20 demo profiles, the steps of the README quick start reproduce the manuscript's stored
representations (cosine similarity 1.000000, CPU versus the original GPU run). Without
`position_ids` the encoder falls back to sequential positions and the representation is not the one
reported.
