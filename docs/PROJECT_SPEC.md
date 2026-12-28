# F1-SIM — architecture, implementation status and evaluation specification

## Objective and scope

Understand the relationship between race context (circuit, weather, race length) and observed pit stops. Produce explainable count and lap predictions, a reproducible held-out evaluation and illustrative side-by-side race visualizations. Historical behavior is a prediction target; it is not ground truth for the optimal strategy.

## Current architecture

```text
FastF1 race sessions and weather
  -> cached acquisition and pit-event extraction (data_collect.py)
  -> driver/race aggregate features (CSV)
  -> numerical imputation/scaling + categorical encoding (training scripts)
  -> Random Forest classifier (stop count) + regressor(s) (lap timing)
  -> serialized model artifacts and tabular example (test.py)
  -> telemetry/chart experiments (simulatea.py, simulate2.py)
```

The scripts contain different generations of experiments; they do not yet constitute one consistent, versioned pipeline.

| Capability | Status | Evidence and boundary |
|---|---|---|
| Historical race data ingestion and aggregation | Code present | `data_collect.py` enumerates FastF1 race sessions (2021–2023 in its main execution), derives weather and track metadata, groups observed pit events by year/track/driver, and writes `f1_pitstop_data.csv`. |
| Bundled research datasets | Artifact present | Raw-named 1950–2024 CSV: 26,759 data lines; realistic feature CSV: 884 data lines, excluding headers. Filename range alone does not verify source coverage or provenance; unique, valid and held-out counts require profiling. |
| ML models | Code/artifacts present, reproducibility partial | `f1_train.py` uses Random Forest classifiers/regressors, preprocessing and grid-search; the legacy `train2.py` takes a different artifact path. Count and lap models and plots are present; compatibility is not independently confirmed. |
| Model inference sample | Code present, not rerun | `test.py` composes a sample count-model input then per-stop timing features and prints predictions. |
| Historical visualization | Code present, not rerun | `simulatea.py` reads FastF1 telemetry and animates historical drivers; `simulate2.py` illustrates predicted stops with a fixed delay. The delay is not a physically calibrated race model. |
| Counterfactual simulation | Partial | `simulate.py` sketches seeded safety-car scenarios and evaluation, references incomplete predictor/feature-construction helpers and has placeholder race/pit assumptions. |
| Benchmark and optimization | Planned | No verified held-out accuracy, MAE, baseline lift, or total race-time benefit recorded by this audit. No reproducible complete optimizer or deployment. |

## Data and evaluation contract (proposed)

### Input and output

- Input per race/driver: stable event and driver IDs; season, track type, circuit length, total laps, weather available at prediction time, and source/version metadata.
- Labels: pit-stop count and ordered stop laps extracted by a documented method. Distinguish pit-in/pit-out records and ensure one pit event is not counted twice. Include drivers with zero stops and explicitly handle DNFs, sprint events, red flags and unavailable labels.
- Output: predicted count, ordered bounded lap predictions and uncertainty; attach model/data version and reason for abstention when required data is missing.
- No historical outcome or post-event weather features may enter a pre-race evaluation unless explicitly marked as retrospective analysis.

### Evaluation protocol

1. Record source URL, license/usage terms, access date, file hashes, schema, missingness, duplicate checks and dataset counts before filtering. Separate raw from curated versions and download cache.
2. Validate count/sequence consistency, lap range (1 through race length), monotonic pit sequence and one row per declared grouping key.
3. Hold out entire races/seasons before fitting data transformations or hyperparameters. Fit imputers, encoders and selectors only on training folds. Split lap targets by race/driver group as well as count labels to prevent leakage between stops.
4. Compare against transparent baselines: modal count by historical track class and median pit lap by count/track; fall back to global train-set estimates for unseen groups. Report count accuracy, macro-F1, confusion matrix, lap MAE and RMSE by stop position; include sample sizes, missing-label policy, group breakdown and seed.
5. Treat counterfactual time as model-dependent: calibrate a lap-time/stint predictor from permitted historical telemetry, estimate pit loss by event, apply realistic safety-car/compound assumptions and record uncertainty. Compare a declared baseline and candidate under identical seeded scenarios. Report mean, median and percentile delta with assumptions, not real-world causal savings.
6. Keep timing predictions and policy optimization as distinct claims. Require an explicit decision objective, constraints and model uncertainty before describing an optimizer.

## Reproduction boundaries

- `f1_train.py` currently has an inconsistent appended metadata/CLI section around its final `try` block, unresolved example variable names and multiple artifact conventions. Treat it as a research script pending syntax and entrypoint fixes.
- Existing training preparation fills some values before splitting, uses random row splits and evaluates samples of the same historical corpus. That is insufficient for a generalization claim. Its list parsing uses `eval`; replace with validated structured parsing before reading untrusted CSVs.
- Existing serialized models are unverified historical artifacts; do not deserialize untrusted files. Establish a pinned dependency manifest, artifact hashes and feature schemas before reproducing results.
- Run collection and simulations with approved data and cache; no live racing control, financial or safety-critical use.

## Acceptance criteria (future release)

A clean checkout can install a pinned environment; a deterministic fixture validates extraction and feature schemas; train/evaluate commands complete with a group/time holdout and emit machine-readable metrics, split IDs and dataset/model checksums; sample predictions stay in valid lap order; simulator tests cover fixed edge cases with recorded assumptions; all results link to the exact commit. No threshold or performance gain is claimed until measured.
