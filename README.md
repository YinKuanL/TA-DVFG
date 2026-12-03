# TA-DVFG

**Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views**

Yin-Kuan Liang (Durham University), Yan Gao (University of Cambridge), Yang Long (Durham University)  
Accepted at AAAI 2027 (Main Technical Track).

[Reproduction guide](REPRODUCE.md) · [Experimental evidence](artifacts/published/README.md) · [Method](main%20experiment/ta_dvfg_hgb_reliability.py) · [Citation](#citation)

TA-DVFG studies collaboration among independently trained predictors over aligned targets and heterogeneous private graph views. Rather than aligning hidden representations, a validation-assisted selector learns sparse communication links over which parties exchange compatible class distributions at inference.

![TA-DVFG method overview](docs/assets/method_overview.png)

## Results

Controlled HGB Hard settings (15 parties; mean ± sample SD over five seeds):

| Method | ACM accuracy (%) | DBLP accuracy (%) |
|---|---:|---:|
| Global Top-k (centralized) | 85.50 ± 2.78 | 90.57 ± 1.04 |
| Full Mesh | 75.52 ± 5.04 | 88.01 ± 1.45 |
| Adaptive Pairwise | 76.41 ± 4.57 | 87.91 ± 1.34 |
| TA-DVFG | 85.54 ± 2.91 | 90.25 ± 1.14 |

These are the original active-readout benchmark results, not a ranking of all deployment policies. TA-DVFG uses about five of 105 possible peer links. On MovieLens-1M with five heterogeneous predictors, it obtains ROC-AUC 0.7516 with 3.20M logical inference scalars, compared with 0.7497 and 10.00M for Full Mesh. The predictive margin is small.

The extended comparison also identifies boundaries: direct subset aggregation is a strong active-only alternative, and recipient-specific mixtures and centralized broadcast can outperform TA-DVFG on local or joint objectives. See [all nine methods at a common capacity](artifacts/published/README.md#extended-deployment-comparison). The method is not claimed to be universally optimal.

## Getting started

Run from the repository root in a Python environment with PyTorch and PyTorch Geometric installed for your platform.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python -m pytest tests/unit -q
```

To summarize the public seed-level evidence without PyTorch or downloading datasets:

```bash
python artifacts/published/summarize.py
python artifacts/published/full_grid/verify.py
```

See [REPRODUCE.md](REPRODUCE.md) for data prerequisites, experiment commands, and the distinction between published summaries, cache replay, and full training.

## Repository

| Path | Purpose |
|---|---|
| [main experiment/](main%20experiment/) and [models/](models/) | Core topology learner and local predictors |
| [experiments/](experiments/) and [configs/](configs/) | Benchmark runners and configurations |
| [artifacts/published/](artifacts/published/) | Public tables, full extended-deployment grid, and dependency-free checks |
| [analysis/](analysis/), [scripts/](scripts/), [tests/](tests/) | Analysis, verification, and tests |
| [paper/source/](paper/source/) | Historical tracked paper source; not the authoritative final author manuscript |

**Scope.** Topology selection uses a central validation evaluator; sparse peer exchange does not require hidden-state alignment. Active readout may collect predictions. The strict label-location variant does not provide formal confidentiality, and prediction messages may leak information. No live-network performance is claimed from logical payload counts.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{liang2027tadvfg,
  title     = {Collaboration without Representation Alignment:
               Sparse Prediction Topology Learning for Vertical Graph Views},
  author    = {Liang, Yin-Kuan and Gao, Yan and Long, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted; proceedings metadata pending}
}
```

A public preprint identifier and final proceedings citation will be added when available. The repository is publicly readable; an explicit software license has not yet been selected by the authors. Dataset terms apply separately.
