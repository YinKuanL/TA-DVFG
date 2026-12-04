# Published experimental evidence

The public evidence includes the full extended-deployment grid and compact historical exports. These are aggregate experimental results, not training data or frozen prediction caches.

| File | Scope |
|---|---|
| [hgb_main_results.csv](hgb_main_results.csv) | Original six-setting active-readout HGB comparison, mean and sample SD (%) |
| [joint_deployment_results.csv](joint_deployment_results.csv) | Historical strict-label joint/active comparison; peer, readout and control separated |
| [k_sensitivity_summary.csv](k_sensitivity_summary.csv) | Historical consensus-depth sensitivity |
| [full_grid/acm_seeds.csv](full_grid/acm_seeds.csv), [full_grid/dblp_seeds.csv](full_grid/dblp_seeds.csv) | All 3,600 configurations, selected scalar and accuracy fields, no individual target predictions |
| [full_grid/matched_payload_summary.csv](full_grid/matched_payload_summary.csv) | All 720 method/setting/budget summaries; original export, byte-identical |
| [deployment_ceiling45.csv](deployment_ceiling45.csv) | All nine policies, both protocols, both objectives, five seeds, common 45-block ceiling |
| [movielens5_seeds.csv](movielens5_seeds.csv) | Five-party ROC-AUC and logical inference payload, five methods and five seeds |
| [movielens15_corrections.csv](movielens15_corrections.csv) | Three corrected baseline cells with archived seed AUCs |

## Extended deployment comparison

ACM Hard and DBLP Hard, 15 parties including three useful predictors, frozen strict-label trajectories, seeds 42–46. The full study used ceilings 0, 8, 12, 16, 20, 24, 28, 32, 40 and 45. The full grid CSVs cover all 3,600 configurations. The compact 45-block slice (360 configurations) is retained for convenience. All policies select their own checkpoint using a validation half separate from the topology/reliability half. Selection is locked before test evaluation. No predictors were retrained.

Protocol A allows unrestricted coordinator access; Protocol B requires the union of direct inference links (including collection and delivery) to satisfy a 15-edge, degree-three limit. The coordinator is party 0; its star can reach at most three other parties. Routed systems are not evaluated. One logical block contains 9,075 (ACM) or 16,228 (DBLP) scalars over the full target universe; coordinator-local consumption counts as logical payload but not physical traffic. These are ceilings, not equal achieved costs.

Objective L = mean of all 15 local accuracies; J = equally weighted active aggregate and local mean. The CSV values are fractions rounded to nine decimals for export, with five achieved block counts. Method IDs:

| ID | Method |
|---:|---|
| 0 | TA-DVFG |
| 1 | Adaptive Pairwise |
| 2 | Adaptive Complementarity |
| 3 | Best Neighbor (fixed neighbor weight 0.15) |
| 4 | Best Neighbor + Mixture (validation-selected neighbor and weight) |
| 5 | Top-Reliability subset + broadcast |
| 6 | Greedy subset + broadcast |
| 7 | Validation-selected broadcast mixture |
| 8 | No collaboration |

Illustrative means at the 45-block ceiling (utility %, achieved blocks in parentheses):

| Dataset / protocol / objective | TA-DVFG | Best Neighbor + Mixture | Top-Reliability broadcast |
|---|---:|---:|---:|
| ACM / A / L | 44.02 (13.6) | 52.19 (8.0) | 87.48 (17.8) |
| ACM / A / J | 65.47 (15.2) | 68.15 (12.8) | 87.48 (17.8) |
| ACM / B / L | 44.02 (13.6) | 52.19 (8.0) | 51.28 (4.0) |
| ACM / B / J | 65.51 (14.0) | 67.18 (10.0) | 67.90 (5.8) |
| DBLP / A / L | 39.33 (16.4) | 46.07 (6.0) | 90.17 (18.6) |
| DBLP / A / J | 64.07 (18.2) | 67.63 (10.0) | 90.17 (18.6) |
| DBLP / B / L | 39.33 (16.4) | 46.07 (6.0) | 45.95 (4.8) |
| DBLP / B / J | 63.36 (14.0) | 67.55 (10.0) | 67.70 (4.4) |

The recipient-mixture comparator changes both neighbor selection and allowed mixing weights; its advantage cannot be assigned to either alone. The fixed-weight baseline is closer to TA-DVFG. With five seeds, paired intervals are exploratory and no equivalence or universal superiority is implied.

## MovieLens

Observed rating rows, chronological 70/10/20 split, train-only fitted features; rating >=4 is positive. Validation accuracy is used for reliability and topology selection; test ROC-AUC is reported. Five-party configuration B=6, m=2, k=2; both 15-party settings B=15, m=5, k=5. All use degree cap 2, tau=0, K=1, eta=0.85 and one final cached state/refresh.

The three corrected 15-party baseline means use the same archived leakage-safe 2026-07-05 experiment version. The older inconsistent table-generation version was not recovered. Five-party seed rows are rounded to twelve decimals here. No new MovieLens training was performed for these corrections.

## Recalculate the compact exports

Run from the repository root:

```bash
python artifacts/published/summarize.py
```

The compact script recomputes means, sample SDs and selected paired t intervals.

For the full grid, run:

```bash
python artifacts/published/full_grid/verify.py
python artifacts/published/full_grid/verify.py --output-dir artifacts/regenerated/extended
```

The full-grid verifier checks the 3,600 unique keys, payload decomposition, ceiling compliance, Protocol B link/degree limits, and the published summary means and sample SDs for included metrics. The optional output computes all paired comparisons for the six original metrics (17,280 comparisons), including exact signed-rank p-values and exploratory 95% paired t intervals. These checks do not rerun model training or selection. The original [selector, protocol and lock manifest](../../analysis/extended_deployment/) are supplied for inspection; the underlying caches and ten validation plan files are not included. See the [reproduction guide](../../REPRODUCE.md).

## Historical figures

[Historical benchmark figures](historical_figures/) are retained byte-for-byte for transparency. They are not necessarily the final camera-ready artwork; use the numerical tables and the final manuscript for corrected values and definitive captions.
