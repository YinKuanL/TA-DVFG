# Full extended-deployment grid

- `acm_seeds.csv`, `dblp_seeds.csv`: 1,800 configurations each, exact selected scalar fields extracted from the supplied per-seed ledger, no per-target predictions, private data or cache paths.
- `matched_payload_summary.csv`: the original 720-row summary (unchanged bytes).
- `verify.py`: checks the complete configuration grid, reported means/SDs for shared metrics, all logical ceilings and Protocol B degree constraints. It also recomputes all 17,280 paired contrasts across six metrics.

The included fields retain checkpoint, active/local/joint utility, validation objective, peer/collection/broadcast payload, endpoint load, graph counts and party-level harm counts. Full seed-level topology identities, validation plans and prediction caches are not included in these compact files.

Run:

```bash
python artifacts/published/full_grid/verify.py
python artifacts/published/full_grid/verify.py --output-dir artifacts/regenerated/extended
```

See the [protocol](../../../analysis/extended_deployment/EXPERIMENT_PROTOCOL.md) and [evidence overview](../README.md). No performance claim beyond these evaluated settings is intended.
