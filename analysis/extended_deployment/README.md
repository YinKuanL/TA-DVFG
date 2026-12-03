# Extended deployment study

Frozen strict-label ACM/DBLP prediction trajectories; all results use seeds 42–46, pre-test policy selection, and the common capacity grid. The original runner, report generator, protocol and validation-lock manifest are preserved byte-for-byte from the completed experiment.

- [Experiment protocol](EXPERIMENT_PROTOCOL.md)
- [Validation lock manifest](VALIDATION_LOCK.json)
- [Public full-grid results and independent arithmetic checks](../../artifacts/published/full_grid/)

The runner was originally executed as `outputs/camera_ready_final_closure/run_closure.py` from the project root, with Python 3.12.16 and NumPy 2.3.5. The report generator also used ReportLab 4.4.9. It expects archived September inputs, strict-label prediction caches, source configs, and the prior evidence recovery files at their original relative paths. The ten individual validation plans, frozen prediction caches, original raw archives, and training data are not redistributed here. The lock records their plan hashes but does not replace those files. Full replay from a fresh clone is therefore not claimed.

The original command sequence was `python .../run_closure.py plan --workers 4`, `python .../run_closure.py evaluate`, then `python .../build_reports.py`. Use a separate working copy if restoring those prerequisites; the execution guard prevents overwriting a completed evaluation. The scripts provide implementation transparency, while the public standard-library verifier validates the numerical exports independently of the unavailable inputs. No additional training or live networking was performed in this study.
