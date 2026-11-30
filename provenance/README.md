# Snapshot provenance

This repository was assembled on November 30, 2026 from the completed GEO542 course experiment, its final reproducible-analysis package, and the corresponding SSL research project.

- `source-copy-manifest.json` records the original and portable source/configuration hashes. `portability.patch` records the path and command-line adaptations; scientific algorithm changes were not part of packaging.
- `original_geo542_single_view_random_20261025.json` and `original_kentucky_spatial_v2_random_main_20260929.yaml` are historical records. Their absolute machine paths are provenance, not the configuration to execute on a new computer.
- `data_catalog.json` records exact archive and payload hashes, restoration destinations and download links. The catalog restores only the 20 required entries from the larger shared Kentucky archive, 36 training/evaluation payload files, and 48 optional original-model payload files.
- `scientific_postprocessing/` contains five original figure/table exporters with their own manifest and limitations.
- `evaluation-source-manifest.json` records the final submission evaluation sources and copied input identities. Inputs themselves reside in Drive.

The original configuration hash is `5e5d4c0f560cd670e3a76a524fbc9699d23c08f0d345b053bd9bfe41307826b7`. The reference adapter validates that identity and original model hashes before substituting storage paths. A new training run uses its portable configuration hash and generates its own selection lock; it must not be represented as the original run.

The selected reference models remain local and were intentionally excluded from cloud upload by the owner's November 30, 2026 decision. Their optional catalog records preserve provenance for local inference restoration. They do not include all candidate checkpoints from the full hyperparameter search. Source snapshots and byte hashes establish identity; they do not by themselves prove that all future executions will yield identical numerical results. See `docs/VALIDATION.md` for tests actually run.
