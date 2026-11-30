# GEO542 evaluation from saved predictions

This layer independently recomputes the final report's core numerical evaluation from fixed predictions and raster-window totals. It complements the repository's training and mapping pipeline. It does not train models or generate full-resolution maps.

## Restore data and run

Download the training-input archive parts from the Drive link in the repository root README, and restore using `tools/install_data.py` as documented there. Six CSV files will be installed in `evaluation/data/`, beside `evaluation/reproduce.py`; they are excluded from Git and verified against the catalog hashes.

From the repository root, using Python **3.12.14**:

```sh
python -m pip install -r evaluation/requirements.txt
python evaluation/reproduce.py
```

`requirements.txt` pins NumPy **2.3.5**, matching the tested evaluation environment. The script resolves input data relative to its own location, so the working directory does not control the input path. It writes four CSV files to `evaluation/results/`; an optional first argument chooses a different output directory:

```sh
python evaluation/reproduce.py path/to/evaluation-results
```

## Verified calculations

- Seven test metrics for each of six model ensembles at the same 5,554 sites: 2,777 recorded landslide sites and 2,777 background sites. Background sites are not field-verified absences.
- Paired intervals from 1,000 shared resamples of 1,375 occupied 2 km blocks, with fixed seed 20261025; class-specific corrected and introduced errors.
- Regional mean susceptibility and stability from totals over 62,292,870 common valid cells. VICReg has lower predictive SD than the supervised CNN in 57,781,926 cells (92.8%).

The numerical checks use full stored precision with the tolerances in `reproduce.py`, not only the rounded paper values. `test_sites.csv` and `raster_window_totals.csv` supply the values used in the calculations. The four `paper_*.csv` files provide reference values and comparison selections for validation. The compact data omits exact site coordinates and full rasters; it cannot reconstruct model training or maps by itself.

## Optional: regenerate the compact inputs

`prepare_inputs.py` is unchanged from the final submission package. It requires an original output-package directory containing:

- `source_data/Figure_05_test_predictions.csv`
- `source_data/Table_03_selected_model_performance.csv`
- `source_data/Figure_05_paired_spatial_block_intervals.csv`
- `source_data/Figure_05_paired_class_decisions.csv`
- `source_data/regional_summary.csv`
- `maps_10m/{logistic,scratch,vicreg}_{mean,sd}.tif` (six complete GeoTIFFs)

This optional step processes full rasters and writes/replaces `evaluation/data/`; preserve a verified copy before regenerating it. It requires Rasterio in addition to NumPy. A separately observed local preparation stack is Python **3.10.19**, NumPy **1.26.4**, Rasterio **1.4.3**, recorded in `requirements-prepare.txt`. It is separate from the tested Python 3.12 evaluation environment; full-raster preparation was not rerun during this packaging check.

```sh
# In a separate Python 3.10.19 environment:
python -m pip install -r evaluation/requirements-prepare.txt
python evaluation/prepare_inputs.py PATH_TO_ORIGINAL_OUTPUT_PACKAGE
```

The two Python source files are byte-identical to the final submission ZIP. See the repository's provenance and validation records for source hashes and the actual validation run. Installing an environment and repeating all model training on a new machine remain separate from this saved-output evaluation check.
