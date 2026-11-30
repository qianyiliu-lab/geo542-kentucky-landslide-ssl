# GEO542 Kentucky landslide susceptibility with self-supervised learning

Portable code and a versioned data restoration workflow for Qianyi Liu's GEO542 Final Project (final submission: November 30, 2026). The study compares single-view ResNet18 initialization strategies with logistic regression for 10 m landslide susceptibility mapping in six eastern Kentucky counties.

The backup includes the code and inputs needed to **retrain the course models and generate complete regional maps**. This public GitHub repository contains code, configurations and documentation. Google Drive files, available to anyone with the links, contain the training data and 12 upstream SSL encoders used to initialize the course experiment. The 35 final selected map models are intentionally not uploaded, following the owner's November 30, 2026 decision.

## Get the data

- [GEO542 data folder: training inputs and checksums](https://drive.google.com/drive/folders/1-UAPaRbbj0VFvi-y4f9f-Kjx3baVPWRj)
- [Shared Kentucky conditioning-factor and inventory archive](https://drive.google.com/file/d/11nMkJZ78IZCsRtPareXZNmsxDT3Ikxi0/view?usp=drivesdk)

The code repository is public, and both Drive locations allow anyone with the links to view and download the files without requesting access. Viewers cannot edit the Drive files. The Kentucky archive is reused from the SSL project without duplicating or moving it. Its 20 required files were matched against the actual GEO542 inputs using SHA-256.

| Download | Purpose | Compressed bytes |
|---|---|---:|
| `Kentucky-SSL-Six-County-10m-Conditioning-Factors-and-Landslide-Inventory_2026-11-12.zip` | Original aligned rasters, masks, boundary and spatial protocol inputs | 2,562,324,392 |
| `GEO542-Kentucky-SSL-Training-Inputs_2026-11-30.zip.part*` | Frozen samples/splits, normalization, patch caches, 12 original SSL encoders, six evaluation CSVs | 2,121,979,945 combined |

The **22 training parts are uploaded**. The optional final-model archive is excluded from the cloud backup by owner decision; its catalog status is `excluded_by_user_decision`. Retraining creates new fitted models and complete maps without that archive. The 12 initialization encoders already included in the training inputs are retained; they are distinct from the 35 final map models.

Download every numbered part of an archive, retaining its exact filename. These are byte segments of a ZIP, not independently extractable ZIPs. If Drive wraps a multi-file download in another ZIP, extract that wrapper first. Put the original Kentucky ZIP and the downloaded parts in one folder, then run from this repository:

```console
python tools/install_data.py --downloads "PATH_TO_DOWNLOADS"
```

The installer uses only the Python standard library. It checks each part, joins it into a complete ZIP under `PATH_TO_DOWNLOADS/assembled/`, checks the complete ZIP, then extracts and verifies only the required files into their expected paths. It accepts complete ZIPs too. Add `--with-reference` only if the optional reference archive is available locally. Use repeated `--downloads` arguments for separate download folders. It refuses to overwrite an existing file with different contents.

```console
python tools/install_data.py --downloads "PATH_TO_DOWNLOADS" --verify-only
```

`provenance/data_catalog.json` is the machine-readable source of filenames, links, byte sizes, destinations and SHA-256 hashes. Keep download/assembly space separate from the training output budget; the full course preflight requires **130 GiB free on its output volume**.

## Reproduce

Choose the route needed; do not launch the full grid merely to check that data restoration worked.

1. **Recompute the reported numerical results.** In a separate Python 3.12.14 environment, install `evaluation/requirements.txt` and run `python evaluation/reproduce.py`. This reproduces 42 metrics, paired block intervals, class-specific errors and regional summaries from saved predictions/totals. See [evaluation instructions](evaluation/README.md).
2. **Retrain and map.** Create the documented training environment, run course preflight, then smoke and execute; run analysis and regional mapping afterward. The grid contains 2,025 CNN jobs plus logistic selection. See the exact commands in [training and full mapping](docs/TRAINING.md).
3. **Local-only original-model mapping.** The preserved reference route works only when the original selected models are available locally; these final weights are not part of the cloud backup. See the [local reference guide](docs/TRAINING.md#full-maps-from-the-original-selected-weights). Use the retraining route for a new computer restored from GitHub and Drive.
4. **Optionally regenerate upstream SSL encoders.** The original course experiment starts from the supplied 12 encoders. The preserved upstream runner can retrain those encoders from the raw rasters and fixed centers, with outputs isolated from the archived encoder bank. See [upstream SSL instructions](docs/TRAINING.md#optional-upstream-ssl-regeneration).

Training setup:

```console
conda env create -f environment-training.yml
conda activate geo542-training
python scripts/run_geo542_single_view.py --config configs/geo542_single_view_random_20261025.json --mode preflight
```

The environment files record the observed validation stack; they are not a recovered historical lockfile. A clean environment installation and full new training have not been performed as part of this backup. CUDA GPU inference was checked on the restored inputs; see [validation evidence and limits](docs/VALIDATION.md).

Complete mapping produces eight GeoTIFFs over 62,292,870 valid 10 m cells: mean and SD for Scratch, VICReg and logistic regression, plus two VICReg-minus-Scratch differences. The original pipeline does not produce full maps for all six evaluated families.

## Code and reuse index

| Entry or component | Role |
|---|---|
| `tools/install_data.py` | Hash-verified archive assembly and selective restoration |
| `scripts/run_geo542_single_view.py` | Course preflight, smoke, resumable training and final evaluation |
| `src/geo542_single_view.py` | `LocalPatchDataset`, `SingleViewResNet18`, `build_manifest`, `fold_indices`, `scores`, `bootstrap_intervals`, model selection and training |
| `scripts/analyze_geo542_single_view_results.py` | Course result summaries and analyses |
| `scripts/run_geo542_regional_mapping.py` | Tiled full-region inference; `views`, `batch`, `models`, `predict` |
| `scripts/qa_geo542_regional_mapping.py` | Full-map alignment, counts, arithmetic and prediction checks |
| `src/geo542_portable.py` | `load_reference_inference_config`: validates historical model/configuration identities and substitutes runtime paths |
| `scripts/prepare_geo542_ssl_inputs.py` | Stages fixed protocol inputs for an isolated upstream SSL run |
| `scripts/15_run_kentucky_spatial_v2_ssl.py` | Original upstream SSL entry point |
| `evaluation/reproduce.py` | Independent final numerical reproduction |
| `provenance/scientific_postprocessing/` | Original table/figure exporters retained as archival source |

These are research components coupled to the archived protocol, configurations and data schemas, not a general-purpose installable library. Start reuse with a new configuration/output directory and retain the original snapshot. The optional historical figure exporters retain absolute paths and layout dependencies; reproducing the final Word/PowerPoint typography and every publication figure is outside the verified portable workflow.

## Reproducibility boundaries

Frozen inputs, initialization encoders, seeds, selection logic and source hashes are backed up. Different GPU/software stacks can change fitted weights and selected settings; fresh training is not guaranteed to reproduce historical results bit for bit. Original selected model weights remain local and are intentionally excluded from this cloud backup.

The target region was available during pretraining (transductive learning). Background samples are not independently verified landslide absences, and the spatial holdout had been used in prior experiments. Retain these limitations when reusing or reporting the experiment.

Original source hashes, unmodified historical configurations and the limited path adapters are recorded in `provenance/`. Research data, checkpoints, outputs and local credentials are excluded from Git. See [provenance notes](provenance/README.md) and [validation](docs/VALIDATION.md).
