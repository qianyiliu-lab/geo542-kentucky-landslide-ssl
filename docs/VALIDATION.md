# Validation record

The checks below were executed on **2026-11-30** using the portable repository and data restored from the three archive sets. The original project, original experiment outputs and archived reference selection locks were not modified. No new training or full regional map run was performed during this backup.

These checks included locally retained reference models. After validation, the owner chose not to upload the 35 final map models. The cloud backup retains training inputs and 12 upstream initialization encoders; the reference-model checks below remain evidence of the local validation and do not imply that final models are downloadable.

## Checks completed

| Check | Result |
|---|---|
| Archive restore | Raw Kentucky inputs, course training inputs and optional reference models installed with the recorded SHA-256 checks. |
| Download-part assembly | The actual 22 training and 13 reference parts were joined by the distributed installer; both resulting ZIPs matched the original byte sizes and SHA-256 hashes. |
| Python syntax and scientific source comparison | 35 core Python files parsed. AST comparison verified 41 original scientific functions/classes unchanged across the course model/runner, mapping transformation/model prediction functions and upstream SSL runner. |
| CLI imports | Course runner, mapping runner and mapping QA `--help` commands succeeded. |
| Course manifest | 2,025 unique CNN jobs, 405 for each of five initialization families. |
| Reference provenance adapter | All 35 model hashes and the original config identity verified; modified scientific configuration and simulated changed checkpoint checksum were rejected. |
| Restored course CPU preflight | Passed in about 6.20 seconds; checked cache values, frozen splits, normalization and all 12 source encoders. |
| Optional upstream SSL preparation | Three frozen protocol inputs copied into the separate regeneration output tree; preparation succeeded in about 1.84 seconds. |
| Optional upstream SSL preflight | Passed in about 1.78 seconds; 12 jobs, 50,000 training centers, 50,000 monitor centers and 14 numerical normalization channels. No optimization run. |
| Restored original-model map preflight | Passed in about 9.33 seconds; loaded 30 CNN models and five logistic models and evaluated exactly 64 held-out locations. No full regional map generated. |
| Archived lightweight evaluation | Separate evaluation environment reproduced all 42 test metrics, paired block intervals, class decisions and regional summaries; see `evaluation/README.md`. |

The course preflight confirmed 12,928 balanced development samples, 5,554 balanced held-out samples and 34,927 disjoint monitor centers. The five validation folds contain 2,563 / 2,680 / 2,590 / 2,534 / 2,561 samples. The test features and scores were not read by that training preflight; the separate inference preflight intentionally used 64 retained test locations to check archived model reproduction.

## Bounded map reproduction results

Raster-derived normalized patches matched the stored local patches with **maximum absolute error 0.0**. Differences against the archived test predictions were:

| Quantity | Maximum absolute difference |
|---|---:|
| Scratch mean | 0.00017905995407108133 |
| Scratch population SD | 0.00016950778583908754 |
| VICReg mean | 0.00006514845581051532 |
| VICReg population SD | 0.00009531488132476229 |
| Logistic mean | 0.000000026688067755742395 |
| Logistic population SD | 0.00000000091088057929678 |

All passed the original map preflight tolerance of 0.001. The expected regional domain is 62,292,870 valid cells; only 64 locations were evaluated in this packaging check. Full-map execution and full-map QA remain the documented user-run steps in `TRAINING.md`.

## Environment evidence

The observed training/inference environment was Python **3.9.24** on Windows, PyTorch **2.3.1**, CUDA build **11.8**, cuDNN **8700**, and an NVIDIA GeForce RTX 4090. The existing environment successfully executed the checks above. Exact observed package versions are recorded in `provenance/environment-training-observed.json` and the direct-dependency pins in `requirements-training.txt`.

`environment-training.yml` is a starting installation recipe based on those observations. It preserves the observed Conda Python/PyTorch/CUDA versions and references the pip dependency snapshot. **No clean environment installation or dependency solve was performed**, and these files are not a complete transitive lock or proof of the historical experiment environment. Geopandas, Shapely, Fiona and Pyogrio were not installed in the validated environment and are not required by the documented course/mapping/SSL-preflight paths; some retained legacy or archival helper functions may need additional packages if invoked separately.

The lightweight evaluation package uses its own observed Python 3.12.14 / NumPy 2.3.5 environment. Keep that evaluation recipe separate from the training snapshot.

## Remaining limits

- The 2,025-job course training, ten-case training smoke mode and optional 12-job upstream SSL training were not rerun during backup. GPU optimization can be affected by hardware, library versions and mixed precision. Retraining is not claimed to be bitwise identical.
- Full maps were not regenerated during packaging. The restored selected weights, preprocessing and finite test inference passed the original tolerance checks; the map runner and independent map QA still need to finish when generating a new complete output.
- The reference model archive contains the 35 models used for the original three-group maps, not all 75 final CNN models across the five initialization families and not the complete 2,025-candidate search history.
- Five scientific publication exporters are archived unchanged with historical-path limitations in `provenance/scientific_postprocessing/README.md`. They are not part of the validated portable training/map command sequence.
- All source/data hashes identify the packaged bytes. Hash equality alone does not establish scientific validity, model generalization or external validation.

Machine-readable check summaries are in `provenance/validation/`. New training outputs receive the portable config digest; original-model inference preserves the original config digest and records runtime path substitutions separately.
