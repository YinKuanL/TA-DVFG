# MovieLens-1M

The MovieLens experiment studies a constructed heterogeneous prediction interface on observed rating rows, not a naturally occurring multi-organization federation. Five predictors use interaction, user profile, temporal/popularity, movie metadata and genre-similarity views. The controlled 15-party Main/Hard variants add weak predictors.

## Protocol

- Download [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) under its original terms.
- Sort by timestamp, user ID and movie ID; split chronologically 70/10/20.
- Positive label: rating >=4. No negative sampling.
- Train-only preprocessing and fitting; validation accuracy for reliability and topology selection; test ROC-AUC.
- Seeds 42–46. Eight local epochs, one final cached prediction state and one adaptive topology refresh.

| Setting | Parties | Edge budget | Minimum links | Effective top-k |
|---|---:|---:|---:|---:|
| Five | 5 | 6 | 2 | 2 |
| Main / Hard | 15 | 15 | 5 | 5 |

All use degree cap 2, gain threshold 0, one consensus step and self-weight 0.85.

## Run

See the explicit commands in [REPRODUCE.md](../../REPRODUCE.md#movielens-1m) and [the recovered configuration](../../configs/movielens/defaults.json). The synthetic smoke option can exercise the runner without downloading data.

```bash
python experiments/movielens/run_movielens_tadvfg.py --synthetic-smoke --seeds 42 --local-epochs 2 --output-dir outputs/movielens_smoke
```

The runner writes seed-level metrics, party performance, summary CSVs and topology JSON to the specified output directory. No data or trained prediction caches are included here.

## Published results

[Five-party seed AUC/payload](../../artifacts/published/movielens5_seeds.csv) · [15-party corrections](../../artifacts/published/movielens15_corrections.csv)

These results distinguish logical inference payload from measured network traffic. See the public evidence README for the statistical and deployment limitations.
