# Reproducing TA-DVFG

Run from the repository root. Distinguish verification of published numbers from replay on original cached predictions and full training.

## 1. Public evidence (no downloads or ML dependencies)

```bash
python artifacts/published/summarize.py
python artifacts/published/full_grid/verify.py
```

The compact public exports cover original summary tables, all 3,600 extended deployment configurations (with a convenient 45-block slice), five-party MovieLens seed results, and corrected MovieLens-15 baseline cells. The scripts recalculate descriptive statistics, check payload and degree constraints and optionally export the full paired statistics. They are not independent reruns of model training or topology selection. See [data dictionary and protocol](artifacts/published/README.md).

## 2. Local algorithm checks

Install PyTorch/PyTorch Geometric compatible with your platform and the remaining dependencies in [requirements.txt](requirements.txt). Activate a virtual environment first.

```bash
python -m pytest tests/unit -q
```

Unit tests cover method invariants and synthetic MovieLens leakage checks. The broader smoke, package and paper-value verifiers may require original artifacts not in this public checkout. Do not interpret missing inputs as a successful full reproduction.

## 3. Full experiments

The historical runner commands below are provided for researchers with the required datasets, compatible dependencies, adequate disk and compute. They were not freshly executed as part of the public repository update. Use new output directories and do not overwrite archived evidence.

### HGB

Obtain the ACM, DBLP and IMDB HGB datasets using PyTorch Geometric. The experiment planner and saved [configs/hgb/defaults.json](configs/hgb/defaults.json) document the headline configuration; the direct engine defaults include historical settings.

```bash
python experiments/run_cached_core.py --datasets ACM,DBLP,IMDB --settings main,hard --seeds 42,43,44,45,46 --epochs 300
python experiments/run_nested_weak_scaling.py --datasets ACM,DBLP --seeds 42,43,44,45,46 --epochs 300
```

HGB graph views and weak-party constructions are controlled settings. Data and caches are not redistributed in this repository.

### MovieLens-1M

Download the original dataset from [GroupLens](https://grouplens.org/datasets/movielens/1m/) under its terms. Place ratings.dat, users.dat and movies.dat in data/movielens/ml-1m. The validation metric is accuracy and the reported test metric is ROC-AUC.

```bash
python experiments/movielens/run_movielens_tadvfg.py --data-dir data/movielens/ml-1m --output-dir outputs/movielens_five --seeds 42,43,44,45,46 --setting five --num-parties 5 --local-epochs 8 --adaptive-edge-budget 6 --adaptive-min-edges 2 --matched-edge-count 2 --max-degree 2 --adaptive-min-gain 0 --pred-consensus-steps 1 --pred-self-weight 0.85
python experiments/movielens/run_movielens_tadvfg.py --data-dir data/movielens/ml-1m --output-dir outputs/movielens_main15 --seeds 42,43,44,45,46 --setting main --num-parties 15 --local-epochs 8 --adaptive-edge-budget 15 --adaptive-min-edges 5 --matched-edge-count 5 --max-degree 2 --adaptive-min-gain 0 --pred-consensus-steps 1 --pred-self-weight 0.85
python experiments/movielens/run_movielens_tadvfg.py --data-dir data/movielens/ml-1m --output-dir outputs/movielens_hard15 --seeds 42,43,44,45,46 --setting hard --num-parties 15 --local-epochs 8 --adaptive-edge-budget 15 --adaptive-min-edges 5 --matched-edge-count 5 --max-degree 2 --adaptive-min-gain 0 --pred-consensus-steps 1 --pred-self-weight 0.85
```

The runner derives the effective top-k from the matched edge count. The [configuration manifest](configs/movielens/defaults.json) distinguishes the published five- and fifteen-party settings. The three corrected 15-party baseline values are documented in the public evidence.

### Additional analysis

See [analysis/](analysis/), [experiments/](experiments/), and the historical [provenance map](docs/RESULT_PROVENANCE.md). Many cache-replay and package scripts require original ignored results/outputs and archived prediction trajectories that are not in this checkout. The historical environment snapshot is in [environment/](environment/); it is not an exact environment record for every experiment. The final extended comparison used Python 3.12/NumPy on CPU with frozen predictions; historical selector timing was recorded as CUDA, without complete device/version metadata.

### Extended deployment replay

See [analysis/extended_deployment/](analysis/extended_deployment/). The original runner, report generator, protocol and validation-lock manifest are public. To replay the original selection, restore the original archived prediction caches and September artifacts in their recorded relative paths, as well as the archived validation plans when rebuilding reports. Those inputs are not redistributed here. A fresh clone cannot execute the full replay without them. The public full-grid evidence checks do not require these inputs.

## Integrity and scope

Keep train/validation/test boundaries intact. Select policies and checkpoints from validation only. Use replayed best-validation topology rather than last-refresh edge metadata. Separate inference payload, control costs and training communication. Do not interpret modeled logical scalar counts as measured network traffic. The method provides no formal privacy guarantee. The repository is a research-code and evidence release, not the manuscript workspace. Use the final author-approved manuscript for the paper; historical manuscript checks are optional and require the original source snapshot.
