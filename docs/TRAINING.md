# Training and full regional mapping

Run commands from the repository root after restoring the Drive archives as described in the root README. The course input archive supplies `data/source_outputs/` (fixed samples, splits, normalization and three local patch caches) and `data/source_encoders/` (12 original upstream SSL encoders). The Kentucky archive supplies the original 13 rasters, validity/exclusion masks, positive-center index and boundary under `Conditioning factor preparation/data/processed/`. The optional reference archive supplies `data/reference_run/` only when available locally; the owner chose not to upload the 35 final map models.

Use the documented training environment. The current code was preserved from the original project, with the path adapters listed in `provenance/portability.patch`. `provenance/source-copy-manifest.json` records original and copied SHA-256 digests. These checks establish source and input identity; a full fresh training run was not executed as part of this backup.

## Reproduction levels

| Route | Inputs and output | What it establishes |
|---|---|---|
| Archived evaluation | `evaluation/` code and its archived CSV inputs | Recomputes report metrics, paired intervals and regional summaries from captured predictions/statistics. |
| Local-only reference model mapping | Original 35 map models plus raw rasters and frozen normalization; final models excluded from cloud backup | Regenerates full regional rasters from locally retained original weights. No training. |
| Course retraining | Original 12 SSL initial encoders plus fixed local caches/splits | Repeats all 2,025 CNN jobs, logistic selection, final evaluation and full maps using newly trained course models. |
| Optional upstream SSL | Raw rasters, fixed 50,000 training and 50,000 monitor centers | Regenerates the 12 upstream initial encoders, then permits another course run with those new encoders. This is a new run, not the historical encoder bank. |

GPU, CUDA/cuDNN, numerical library versions and mixed precision can change fitted weights, selected settings and scores. Fixed seeds and frozen data do not guarantee bitwise identical retraining on another machine. Reference inference checks original checkpoint identities and the retained test-prediction tolerances. New training receives a new config digest and selection lock; it is never labeled as the original run.

## Course retraining

The default portable config is `configs/geo542_single_view_random_20261025.json`. Only its three storage roots differ from the archived original. Outputs go to `outputs/geo542_course/`; source data and original encoder weights remain inputs.

```console
python scripts/run_geo542_single_view.py --config configs/geo542_single_view_random_20261025.json --mode preflight
python scripts/run_geo542_single_view.py --config configs/geo542_single_view_random_20261025.json --mode smoke --device cuda
python scripts/run_geo542_single_view.py --config configs/geo542_single_view_random_20261025.json --mode execute --device cuda
python scripts/analyze_geo542_single_view_results.py --config configs/geo542_single_view_random_20261025.json
```

Preflight reads and checks the archived caches and encoders; it does not fit models. Smoke **does train** small isolated cases; it must pass before `execute`. Execute fits the logistic baseline, runs/resumes CNN workers, selects models using development data, locks selection, then evaluates the held-out set. Keep code and configuration unchanged when resuming. Use a new output directory for a scientifically changed run.

The design is five CNN initialization families (Scratch, masked reconstruction, contrastive learning, VICReg, SimSiam), nine encoder learning rates, three head learning rates, three seeds and five spatial folds: **2,025 jobs**, 135 settings and 15 realizations per setting. Logistic regression searches nine C values with five spatial folds. Frozen Scratch is retained as a diagnostic and excluded from formal CNN winner selection. The frozen split has 12,928 balanced development samples, 5,554 balanced test samples and 34,927 disjoint stability-monitor centers. Patches are 15 x 15 pixels with 14 numerical channels (including sine/cosine aspect) and one validity-mask channel.

Use a CUDA GPU for the documented training/map workflow. The config uses three concurrent training workers; changing that for hardware capacity changes the run config digest and should be done before starting. **The actual course preflight requires at least 130 GiB free on the output volume.** The inherited `minimum_free_gib: 30` config field is not used by this runner and does not override that safeguard. The completed historical run recorded 223,036.53 summed job-seconds (about 62 summed job-hours), not 62 wall-clock hours. Runtime depends on hardware and contention; no new-machine timing guarantee is implied.

## Full maps from newly trained course models

Run only after course `execute` has completed final evaluation:

```console
python scripts/run_geo542_regional_mapping.py --mode preflight
python scripts/run_geo542_regional_mapping.py --mode benchmark
python scripts/run_geo542_regional_mapping.py --mode execute
python scripts/qa_geo542_regional_mapping.py
```

All four commands default to the portable course config and `Conditioning factor preparation/config/geo542_spatial_v2.yaml`. Mapping accepts `--config`, `--spatial-config`, `--output`, `--tile-size` (256) and `--batch-size` (2048). QA accepts `--config`, `--spatial-config` and `--map-dir`. Use matching paths across commands. Mapping preflight loads 30 CNN models and five logistic models on the GPU and checks 64 held-out patches; it is a bounded inference check, not a configuration-only operation. A smaller batch can reduce activation memory, but all selected map models remain resident on the GPU.

The original course mapped three comparison groups: **Scratch, VICReg and logistic regression**. It produces eight full-resolution GeoTIFFs covering 62,292,870 valid 10 m cells: mean and population SD for each group, and VICReg-minus-Scratch mean/SD differences. All six families are evaluated on held-out samples, but this original mapping pipeline does not create full maps for every family. CNN SD uses 15 seed-fold models; logistic SD uses five fold models. Tiled inference resumes within an unchanged inference contract. The final QA checks alignment, valid-cell counts, difference arithmetic, checksums and held-out predictions.

## Full maps from the original selected weights

This route requires locally retained original models. They are intentionally excluded from the cloud backup by the owner's November 30, 2026 decision. For a new computer with only the GitHub/Drive backup, use course retraining and mapping from newly trained models above. If the optional reference archive is already available locally, restore it and use a separate output folder:

```console
python scripts/run_geo542_regional_mapping.py --reference-run data/reference_run --output outputs/geo542_reference_maps --mode preflight
python scripts/run_geo542_regional_mapping.py --reference-run data/reference_run --output outputs/geo542_reference_maps --mode execute
python scripts/qa_geo542_regional_mapping.py --reference-run data/reference_run --map-dir outputs/geo542_reference_maps
```

The inference-only adapter verifies the original configuration, selection lock, winner table, logistic selection, normalization and all 35 checkpoint hashes against the original mapping contract. It preserves the **original config SHA-256** and records runtime path substitutions separately in the new inference contract. It does not rewrite historical locks or train new models under that identity. The reference archive contains the 30 selected map CNNs and five logistic models; it does not contain every candidate from the 2,025-job search, so it cannot resume that search or re-evaluate all candidate CNNs.

## Optional upstream SSL regeneration

This is additional computation beyond the original course experiment. The original course reused the supplied encoder bank. Prepare only the frozen protocol inputs in an isolated output tree, then run the preserved upstream SSL runner:

```console
python scripts/prepare_geo542_ssl_inputs.py
python scripts/15_run_kentucky_spatial_v2_ssl.py --config "Conditioning factor preparation/config/geo542_spatial_v2.yaml" --mode preflight
python scripts/15_run_kentucky_spatial_v2_ssl.py --config "Conditioning factor preparation/config/geo542_spatial_v2.yaml" --mode execute --task all --device cuda
python scripts/15_run_kentucky_spatial_v2_ssl.py --config "Conditioning factor preparation/config/geo542_spatial_v2.yaml" --mode aggregate
```

Four tasks x seeds 42/43/44 produce 12 jobs (maximum 50 epochs each). These use dual 15 x 15 and 31 x 31 views, distinct from the course single-view downstream model. With no dual-view caches present, the preserved loader reads patches from the raw rasters on demand; the large global caches are not required in the backup. This route can be slower and has not been rerun as part of packaging. Regenerated weights go to `outputs/spatial_v2_regenerated_ssl/checkpoints/stage2_ssl_pretraining/`. To use them downstream, copy the course JSON to a new config, set `source_encoders` to that directory, and choose a new `output_root`. Retain the original frozen split and local caches. Do not overwrite the archived initial encoders or the original reference run.

## Scientific scope and optional post-analysis

The target region was available during SSL pretraining (transductive). Label-zero samples are fixed uniform random background samples, not independently verified non-landslide absences. The outer spatial holdout had been used in earlier experiments; it is not a new external validation cohort. The preserved code maintains these limitations.

`scripts/evaluate_geo542_scratch_lr_diagnostic.py` is an optional historical post-hoc test diagnostic, separate from model selection. It contains assertions tied to the original validation-selected head learning rates. A new training run can select different heads, so do not treat that optional script's historical assertions as a general training success criterion. The core course runner, final evaluation, analysis and map QA are the documented primary route.

Five original scientific table/figure exporters are preserved in `provenance/scientific_postprocessing/` with their own source hashes and dependency notes. They retain historical filesystem paths and, in some cases, earlier exported table/figure dependencies; they are archival source, not advertised as standalone portable commands. Full raster regeneration and the main training/evaluation routes above do not require those publication-layout scripts.
