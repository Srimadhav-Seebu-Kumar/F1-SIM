# F1-SIM | Formula 1 pit-stop strategy research

F1-SIM explores whether historical race context can help predict pit-stop count and timing. It combines Formula 1 telemetry, tabular machine learning and race visualizations in an offline research prototype. Its engineering goal is a reproducible comparison of suggested and historical strategies, not a claim that a prediction is an optimal race decision.

**Status:** research prototype. Training and visualization scripts, CSVs and serialized model artifacts are present; a clean, independently reproduced benchmark and complete counterfactual simulator are not yet established.

## At a glance

- **Data engineering:** FastF1 race-session and weather collection, driver/race aggregation, circuit and weather features.
- **Machine learning:** scikit-learn preprocessing, Random Forest stop-count classification and lap-timing regression.
- **Visualization:** historical track trajectories and actual-versus-suggested pit-lap charts using Matplotlib.
- **Data snapshot:** 26,759 data lines in the bundled `Formula1_Pitstop_Data_1950-2024_all_rounds.csv`; 884 data lines in `f1_pitstop_data_realistic.csv` (excluding headers, counted in a repository audit; not independently verified unique observations or training sample sizes).
- **Open work:** leakage-resistant evaluation, deterministic strategy simulation, reproducible dependency locking and generated model metadata.

## How the repository is organized

| Component | Source | Role |
|---|---|---|
| Data collection | [data_collect.py](data_collect.py) | FastF1 retrieval, lap/weather aggregation, feature CSV |
| Model experiments | [f1_train.py](f1_train.py), [train2.py](train2.py) | Count classification and lap regressors; legacy artifact alternatives |
| Inference example | [test.py](test.py) | Tabular prediction example using the count/lap artifacts in `models/` |
| Telemetry playback | [simulatea.py](simulatea.py) | Historical race trajectory visualization |
| Strategy illustration | [simulate2.py](simulate2.py) | Historical and predicted pit-lap comparison with a simplified pit delay |
| Counterfactual work | [simulate.py](simulate.py) | Incomplete scenario-evaluation scaffold |
| Research details | [Project specification](docs/PROJECT_SPEC.md) · [Roadmap](docs/ROADMAP.md) | Architecture, evidence, evaluation protocol and milestone acceptance |

## Reproducing the available examples

Use a dedicated Python environment, check dependency compatibility with the saved scikit-learn artifacts and use only trusted local model files. The current repository does not provide a verified pinned environment. Typical dependencies include `fastf1`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` and `joblib`.

From the repository root, the intended commands are:

```bash
python test.py       # existing count/lap model prediction example
python simulatea.py  # historical telemetry visualization; requires FastF1 data access
```

Use API caching for FastF1 and respect its source terms. Do not run the existing training script as a guaranteed one-command workflow: its appended metadata/CLI block requires repair. The simulator also contains incomplete predictor helpers. See the specification for a safe reproduction checklist and known limitations. No command execution or model evaluation was performed as part of this documentation revision.

## Research credit and limitations

The previous README identified the research work *Data-Driven Pit-Stop Strategy Optimization in Formula 1: Simulation, Prediction, and Policy Evaluation*, attributed to Srimadhav Seebu Kumar, Seyan Singampalli and Dr. Dinakaran M. Publication status and a downloadable paper are not established here; add a verified citation when available. FastF1 and Formula 1 data remain subject to their respective source terms.

Predictions are historical research outputs, not live race instructions; no operational deployment, team adoption, accuracy or race-time improvement is asserted.
