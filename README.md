# Importance-informed global forecasting

This repository provides the main implementation and supplementary experiments for the paper's importance-informed global forecasting framework. It contains a limited-history M5 experiment using PooledAR / ImpPooledAR and a long-history Electricity experiment using DeepAR / ImpDeepAR. Series weights can incorporate economic importance, available training-window count and a shrinkage-adjusted pilot error measure. DeepAR uses a series-level loss multiplier to account for its sampling distribution.

The release preserves the reported model and weighting implementations, dataset preparation, fixed final exponents, and relevant experiment configurations. 

## Repository structure

```text
configs/
  m5.json                                  M5 main experiment
  electricity.json                         Electricity main experiment
  supplementary_pooling.json               M5 local vs. pooled AR
  supplementary_m5_misspecification.json   M5 weight sensitivity
  supplementary_electricity_misspecification.json
                                           Electricity weight sensitivity
src/
  data/                                    Dataset preparation and loaders
  models/                                  Pooled AR and DeepAR models
  weights.py, metrics.py, training.py      Weighting, evaluation and training
  release_m5.py, release_electricity.py    Main experiment entry points
  release_supplementary_*.py               Supplementary experiment entry points
tests/                                     Small synthetic tests
```

## Environment

Create a Python environment and install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

Install a PyTorch build compatible with the operating system and, if applicable, CUDA. Full Electricity training is computationally expensive; a compatible GPU is recommended. Configured outputs, datasets, checkpoints and forecast arrays are excluded from version control by `.gitignore`.

## Data preparation

### M5

Download the [M5 Forecasting - Accuracy dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and place `sales_train_validation.csv`, `sell_prices.csv` and `calendar.csv` in a local directory. Then run:

```bash
python -m src.prepare_release m5 --raw path/to/m5 --output datasets/m5/processed-price-tier-daily
```

The price-tier grouping follows the reported retrospective construction: it uses development-period prices available before the first test origin. 

### Electricity

Obtain the [UCI ElectricityLoadDiagrams dataset](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), then either pass the raw text file or explicitly request a download:

```bash
python -m src.prepare_release electricity --raw path/to/LD2011_2014.txt --output datasets/electricity/processed
# Alternatively:
python -m src.prepare_release electricity --download --output datasets/electricity/processed
```

`--limit-series` is available for debugging only; it does not prepare the paper's full dataset. Data preparation must be rerun if the input location or preprocessing is changed.

## Main experiments

All commands below are run from the repository root. Outputs are written locally under `outputs/` by default. Use a new or empty output directory for each M5 run: the entry point refuses to overwrite a nonempty directory. Electricity likewise refuses to overwrite a completed method-and-seed run. To repeat a run, choose a different output location; for Electricity, set `output` in a separate configuration file.

### M5: limited histories

```bash
python -m src.release_m5 --config configs/m5.json
```

To check one dataset and one test origin without running the complete experiment:

```bash
python -m src.release_m5 --config configs/m5.json --panel-limit 1 --origin-limit 1 --methods adaptive_risk --output outputs/m5_smoke
```

The main Adaptive weight exponents are fixed at `(alpha, beta, gamma) = (0.25, 1, 1)`. The reported inverse-variance baseline is represented by its selected exponents `(0, 1, 1)`. AR order and ridge penalty are selected using the short internal validation segment for each dataset and origin. Output includes dataset, category and overall metrics as well as local predictions and per-origin choices.

### Electricity: long histories

The selected exponents are `(alpha, beta, gamma) = (0.5, 0, 0)`. The adaptive inverse-variance baseline, the other ablations and seasonal benchmarks are also available in `configs/electricity.json`.

```bash
python -m src.release_electricity --config configs/electricity.json --method economic_only --seed 11 --device cpu
# Example for a compatible GPU:
python -m src.release_electricity --config configs/electricity.json --method adaptive --seed 11 --device cuda
```

The configuration records the selected stopping epoch for each method and the five paper seeds (`11, 23, 37, 53, 71`). The training entry point uses those fixed choices. A new seed requires an explicit `--epochs` value. For Adaptive, each of `alpha`, `beta` and `gamma` can be set to zero: a zero exponent removes the corresponding weight component. When `gamma` is zero, the reliability pilot is not needed; when it is nonzero, the pilot is trained before the final fit.

## Supplementary experiments

### Pooling under limited histories

```bash
python -m src.release_supplementary_pooling --config configs/supplementary_pooling.json
```

This runs the frozen local-versus-pooled AR comparison over five history-length assignments. Its output path, printed by the command, has the form `outputs/supplementary-local-vs-global/supplementary_<id>`. To generate its summary:

```bash
python -m src.release_supplementary_pooling_report --config configs/supplementary_pooling.json --results outputs/supplementary-local-vs-global/supplementary_<id>
```

Replace `<id>` with the printed identifier. The experiment is an empirical illustration of pooling gain.

### Sensitivity to economic-importance misspecification

Both experiments perturb importance multiplicatively while evaluating with true / unperturbed importance. The M5 configuration reports Adaptive / ImpPooledAR; its relative parameter displacement uses coefficients in the common standardised-design coordinates. The Electricity configuration reports Economic-only / ImpDeepAR.

For M5, the complete main run above already contains ImpPooledAR and Original for all datasets and origins; **reuse those outputs rather than running the main command again**. If you have not run the complete main experiment, run the following command once using a new or empty output directory. The sensitivity experiment reuses the ImpPooledAR per-origin AR order and ridge penalty; Original provides the reference if improvement over the unweighted model is to be calculated.

```bash
python -m src.release_m5 --config configs/m5.json --methods original adaptive_risk
```

After the required outputs are present, run:

```bash
python -m src.release_supplementary_m5_misspecification --config configs/supplementary_m5_misspecification.json
```

If the M5 main outputs are not under `outputs/m5`, update `main_result_root` in the supplementary configuration to point to the chosen output directory.

For Electricity, use the clean ImpDeepAR main experiment for model seeds 11, 23 and 37. The main-experiment example above already creates seed 11; reuse it and only run missing seeds. Also run Original for the same seeds if calculating improvement over that reference. Once the corresponding clean run exists, launch a task for each desired positive noise level, seed and zero-based noise replication. For example, using the seed 11 output already created above:

```bash
python -m src.release_supplementary_electricity_misspecification --config configs/supplementary_electricity_misspecification.json --method economic_only --model-seed 11 --replication 0 --sigma 0.1
```

For zero perturbation, use the clean main-experiment results; the Electricity sensitivity entry point only runs positive noise levels and does not automatically create a zero-perturbation summary. It reselects the stopping epoch on validation data for each positive-perturbation task. The complete grid entails many model fits. Configure `main_result_root` consistently if main outputs are moved. Use a new sensitivity output directory after changing data, the base configuration or the clean run: existing Electricity task directories are not automatically reused or overwritten. These entry points write raw results and diagnostics. When calculating improvements or degradations from multiple runs, use the paper's specified aggregation: aggregate the metric values first and then form the relative change.

## Metrics and tests

The primary point metric is `SWMSE`, corresponding to the paper's `sMSE_w`; `sRMSE_w` and `WMAE` provide supplementary point measures. Electricity additionally reports economic-weighted `CRPS_w` and unweighted central prediction-interval coverage and width. Coverage should be considered alongside width; interval widths are on the original scale.

Run the included synthetic checks with:

```bash
python -m pytest -q
```

Tests involving DeepAR require a working PyTorch installation.

