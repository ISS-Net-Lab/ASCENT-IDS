# ASCENT-IDS

Source code for the paper **"Cross-Domain Few-Shot Class-Incremental Network Intrusion Detection"** (ASCENT-IDS).

ASCENT-IDS learns **new attack classes from only a few samples** of another network domain, **without replaying raw past traffic** and **without forgetting** the old attacks. The encoder is pre-trained once and then **frozen**; only a lightweight **cosine classifier head** is adapted to each new attack (ANIL-style). Past classes are preserved with a **source-data-free** Gaussian replay that stores only per-class mean/variance (μ, σ) — never raw traffic — which keeps the method light on storage and privacy-preserving.

## Method at a glance
- **Frozen-encoder retention** — encoder trained once, never updated during incremental sessions (avoids catastrophic forgetting).
- **Source-data-free replay** — only (μ, σ) per old class are kept; no raw biflows are stored.
- **Benign-merge pre-training** — benign traffic from the base domain is merged during pre-training.
- **Cosine classifier head** — avoids the magnitude collapse of a plain linear head under few-shot adaptation.

## Datasets (not included)
Experiments use **NF-CICIDS2018**, **NF-ToN-IoT**, and a **self-generated CCU testbed** (480-dim NetFlow features), evaluated in **both transfer directions** (CIC→ToN and ToN→CIC). The raw datasets and merged `.npy` arrays are **not** in this repo (size / data-sharing). Paths inside the notebooks point to the lab cluster (DiCOS / Ceph).

## Repository structure
```
notebooks/   Experiment notebooks (*.ipynb)
               Base_exp*      ASCENT-IDS (ANIL) main method
               MAML_exp*      MAML baseline (full inner-loop)
               RFS_exp*       RFS / replay-based baseline
               E2_*  E3_*     baselines & ablations
               E4_*  E6_*     plasticity / sensitivity-to-K / multi-session
               E7_*  E8_*     significance & timing/cost
               E10_* E11_*    replay-budget, CEC baseline, base-class retention
               CCU_/NB15_     third-domain experiments
scripts/     Helper + figure-generation code
               *_CELL.py      experiment cells used by the notebooks
               make_*.py      regenerate the paper figures from results/
               compute_*.py   per-direction / per-class metric computation
results/     Aggregated outputs
               metrics_*.csv  per-class metrics per experiment
               per_seed_*.csv per-seed base/novel/macro-F1 (8 seeds)
figures/     Final figures used in the paper
```

## Reproducing
Seeds: `[27, 42, 123, 2024, 7, 2025, 88, 314]`. K-shot: 10. Pre-train epochs: 50, meta-train epochs: 400.
The notebooks were run on the lab GPU cluster; dataset paths must be updated to wherever the NetFlow data lives. The `make_*.py` scripts regenerate every figure in `figures/` from the CSVs in `results/`.

## Saved models
Trained checkpoints are **not** committed to the git tree (size). Get them from either:
- **GitHub Release** → [`ascent_ckpt.zip`](../../releases) (tag `v1.0-models`), or
- **Lab cluster (Ceph)**: `/ceph/work/ISS_Net_Lab/pretrained_models/yuzuka/ascent_ckpt/`

Both contain the same files:

```
/ceph/work/ISS_Net_Lab/pretrained_models/yuzuka/ascent_ckpt/
    <direction>/seed_<s>/
        encoder.pt     # frozen TabTransformer backbone (the reusable part)
        head.pt        # cosine classifier head
        classes.json   # class_order / meta(base) / novel / enc_dim
```
`<direction>` is `CIC_to_TON` or `TON_to_CIC`; `<s>` is one of the 8 seeds. Each `encoder.pt`
is a plain PyTorch `state_dict` for `TabTransformerEncoder` (see `notebooks/` / `scripts/` for the
class definition). Typical reuse — load the frozen encoder, then fit a fresh cosine head on your own
few-shot classes:

```python
import torch, json
from <your_module> import TabTransformerEncoder   # class is defined in the notebooks/scripts
enc = TabTransformerEncoder()
enc.load_state_dict(torch.load("encoder.pt", map_location="cpu"))
enc.eval()                                         # frozen backbone
meta = json.load(open("classes.json"))             # enc_dim, class_order, ...
```

