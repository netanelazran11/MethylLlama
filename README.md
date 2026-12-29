# MethylLlama

**A self-supervised foundation model for human DNA methylation profiles.**

[![DOI](https://zenodo.org/badge/1276853848.svg)](https://doi.org/10.5281/zenodo.24342984)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/netanelazran1/MethylLlama)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)

MethylLlama is a Transformer encoder pretrained without phenotype labels on 169,120 public DNA
methylation array profiles. Its **methylation Whole-CpG Encoder–Decoder (mWCED)** objective encodes two random
partial views of each profile, reconstructs the measured CpGs withheld from each view from its
256-dimensional sample representation, and aligns the two views of the same profile with a
contrastive term. The pretrained encoder is fine-tuned for chronological age and used frozen for
CNS tumour classification.

<p align="center">
  <img src="docs/images/fig1_methylllama_overview.png" alt="MethylLlama overview" width="100%">
</p>

<sub>Data (a), the two random pretraining views of one profile (b), the encoder (c), the mWCED pretraining objective (d), and downstream use (e): the frozen
encoder for CNS tumour classification, study structure and cross-view consistency; the fine-tuned encoder for
age prediction. [PDF](docs/images/fig1_methylllama_overview.pdf)</sub>

## Key results

| Age prediction, common test set of 2,149 profiles | MedAE (years) | MAE (years) | R² |
|---|---|---|---|
| **MethylLlama** | **3.112** | **4.333** | **0.9365** |
| ElasticNetCV | 3.437 | 4.731 | 0.9322 |
| MethylGPT | 3.701 | 5.105 | 0.9110 |

MedAE gap, paired bootstrap (10,000 resamples): 0.589 years [0.338, 0.815] against MethylGPT,
0.325 years [0.072, 0.594] against ElasticNetCV.

| CNS tumour classification, 91 classes, frozen representation + linear classifier (balanced accuracy) | complete profiles | 5 % of CpGs (trained and tested at 5 %) |
|---|---|---|
| **MethylLlama** | 0.95 | **0.83** |
| best raw-β baseline | **0.97** | 0.56 |
| MethylGPT | 0.84 | 0.49 |

With classifiers trained and tested on incomplete profiles, MethylLlama is the most accurate
representation from 0.5 % to 50 % of the CpGs; the raw-β classifier leads from 80 %. All tables and
intervals: [`results/README.md`](results/README.md).

## Installation

```bash
git clone https://github.com/netanelazran11/MethylLlama && cd MethylLlama
pip install -e ".[analysis,wandb,tutorials]"
bash scripts/download_checkpoint.sh      # weights from Hugging Face into checkpoints/, checksums verified
```

The manuscript ran on Linux with Python 3.11.2; `pip install -r requirements-lock.txt` followed by
`pip install --no-deps -e .` reproduces that environment exactly. `bmfm-targets` is not on PyPI; it is
installed from the BMFM-RNA repository at the commit used for the manuscript.

## Quick start

```python
import torch
from bmfm_targets.tokenization import MultiFieldTokenizer
from bmfm_methylation.shared.data_module import MethylationDataset, WCEDCollator
from bmfm_methylation.llama.finetune_llama import load_wced_llama_checkpoint

encoder = load_wced_llama_checkpoint(
    "checkpoints/pretrained/methyllama_pretrained_epoch85.ckpt").encoder.eval()
tokenizer = MultiFieldTokenizer.from_pretrained("tokenizer")
data = MethylationDataset(h5ad_path="tutorials/data/methylllama_demo_500samples.h5ad",
                          split=None, normalize_age=False)
collate = WCEDCollator(tokenizer=tokenizer, cpg_sites=data.cpg_sites, vocab_size=len(data.cpg_sites),
                       input_ratio=1.0, contrastive=False,
                       genomic_rank_path="resources/cpg_genomic_rank_finetune.npy")

batch = collate([data[0]])
x = torch.stack([batch["cpg_ids"].float(), batch["beta_values"]], dim=1)
with torch.no_grad():
    cls = encoder(input_ids=x, attention_mask=batch["attention_mask"],
                  position_ids=batch["position_ids"]).pooler_output     # (1, 256)
```

Pass the genomic-rank file of the input's CpG panel: `cpg_genomic_rank_finetune.npy` for the
21,368-CpG downstream panel, `cpg_genomic_rank.npy` for the 49,156-CpG pretraining panel.

| Notebook (`tutorials/`) | |
|---|---|
| `quickstart.ipynb` | load the encoder, encode demo profiles, relate the representation to age |
| `age_prediction.ipynb` | the five fine-tuned age models on demo profiles of the test partition |
| `embedding_analysis.ipynb` | UMAP of the representations by age and tissue |
| `reproduce_paper_results.ipynb` | recompute the manuscript's numbers (below) |

The notebooks read the weights from `checkpoints/` when `scripts/download_checkpoint.sh` has written
them there (or from `$METHYLLAMA_CKPT_DIR`), and otherwise download them from Hugging Face.

## Reproducing the manuscript

`tutorials/reproduce_paper_results.ipynb` recomputes the numbers of the manuscript from the result
files in `results/` and checks each against the printed value (403 values, all reproduced in the
environment of `requirements-lock.txt`). It needs no GPU and no data download and runs in a few
minutes on a laptop CPU.

To regenerate the result files from the public data (pretraining, fine-tuning, baselines, MethylGPT,
CNS, pilots and figures), follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository layout

| Path | Contents |
|---|---|
| `bmfm_methylation/` | the model: `llama/` (encoder, β encoder, WCED objective, pretraining and fine-tuning entry points), `shared/` (dataset, view sampling, tokenizer) |
| `scripts/` | every script behind the manuscript, by stage ([`docs/REPRODUCE.md`](docs/REPRODUCE.md)) |
| `objective_pilot/` | contrastive-weight pilot (Supplementary Note 2) |
| `results/` | result files of the original runs ([`results/README.md`](results/README.md)) |
| `tutorials/` | notebooks and a 500-profile demo dataset |
| `tokenizer/`, `resources/` | CpG vocabulary, genomic-rank position ids, CNS sample sheet |
| `configs/` | `paths.example.sh` (copy to `paths.sh`) |
| `docs/` | reproduction guide, provenance of the original runs, Fig. 1 |

<details>
<summary><b>Model details</b></summary>

| | |
|---|---|
| Input | one token per measured CpG: CpG identity embedding + continuous encoding of its β value |
| Encoder | 6-layer pre-norm Transformer, hidden size 256, 4 heads, SwiGLU feed-forward (512), RMSNorm |
| Positions | rotary embeddings (RoPE) with the CpG's **genomic rank** (chromosome, then coordinate) as position |
| Sample representation | CLS token → linear + tanh (pooler) |
| Vocabulary | 49,156 CpGs + 5 special tokens |
| Parameters | 16.6 M (12.6 M in the CpG embedding table) |
| Pretraining | two independent 50 % views; reconstruction of withheld CpGs from the CLS representation; symmetric InfoNCE between views (weight 0.05, temperature 0.1) |
| Fine-tuning (age) | head 256 → 128 → 64 → 1, Huber loss, five folds, predictions averaged |

The encoder is plain PyTorch. Tokenization uses the multi-field tokenizer of
[BMFM-RNA](https://github.com/BiomedSciAI/biomed-multi-omic), the β encoder follows its ScaleAdapt
encoder, and mWCED adapts its Whole-cell Expression Decoder (WCED) to methylation (see `NOTICE`).

</details>

## Data

All data are public. Only the 500-profile demo subset (`tutorials/data/`) and derived result files
(`results/`) are redistributed here.

| Data | Source | Used for |
|---|---|---|
| Pretraining corpus: 169,120 profiles, 49,156 CpGs (EWAS Data Hub, ClockBase) | [MethylGPT](https://github.com/albert-ying/MethylGPT) (Ying et al., 2024) | pretraining; CNS profiles |
| AltumAge collection: 10,988 profiles, 21,368 CpGs | [AltumAge](https://github.com/rsinghlab/AltumAge) (de Lima Camillo et al., 2022; MIT) | age benchmark, frozen probes |
| CNS reference and validation cohorts, GSE90496 and GSE109379 (sample sheet in `resources/cns/`) | Capper et al., 2018; read from the pretraining corpus | CNS classification |
| External CNS cohort GSE215240 (classes from the paper's Supplementary Table 1) | Sturm et al., 2023 | CNS external test |
| HumanMethylation450 manifest, hg38 | [InfiniumAnnotation](https://zwdzwd.github.io/InfiniumAnnotation) (Zhou et al., 2017) | genomic rank |
| Pretraining annotations (`pretrain_metadata.csv.gz`: study, tissue, sex, age, individual) | with the pretraining corpus | data-structure audit, hard negatives |

## Citation

The manuscript is in preparation. Until a preprint is available, please cite this repository:

```bibtex
@software{azran2026methyllama,
  author = {Azran, Netanel and Rosen-Zvi, Michal and Yakir, Benjamin and Danziger, Michael M.},
  title  = {{MethylLlama}: self-supervised foundation modelling of human {DNA} methylation profiles},
  year   = {2026},
  doi    = {10.5281/zenodo.24342984},
  url    = {https://github.com/netanelazran11/MethylLlama}
}
```

Please also cite MethylGPT (Ying et al., 2024, doi:10.1101/2024.10.30.621013), AltumAge
(de Lima Camillo et al., npj Aging 8, 4, 2022), Capper et al. (Nature 555, 469–474, 2018) and
Sturm et al. (Nat. Med. 29, 917–926, 2023) for the data.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
