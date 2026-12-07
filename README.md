# Shift-Robust, Decision-Aware Uncertainty Quantification for RUL Prediction

An academic predictive-maintenance project using the NASA C-MAPSS FD001 turbofan dataset. It predicts how many cycles an engine may have left, estimates uncertainty around that prediction, studies simulated sensor problems, and demonstrates how uncertainty can inform maintenance planning.

> **Academic demonstration only.** Maintenance thresholds and costs in this project are proposed simulation values, not certified aviation maintenance standards or operational maintenance advice.

**Live dashboard:** [Open the Streamlit app](https://shift-robust-dashboard.streamlit.app/)

## What the project does

A single RUL estimate can look confident even when it is wrong. This project develops an end-to-end example that:

1. Explores and prepares engine sensor histories.
2. Trains a baseline Long Short-Term Memory (LSTM) model to predict Remaining Useful Life (RUL).
3. Uses Split Conformal Prediction to turn predictions into uncertainty intervals and conservative lower bounds.
4. Tests model and interval behavior under simulated sensor failures and operating-condition changes.
5. Compares simple maintenance decisions using a transparent, illustrative cost model.
6. Presents the results in an interactive Streamlit dashboard.

The work is limited to **FD001**. FD002, FD003, and FD004 source files and older prepared outputs are kept in a local archive folder, excluded from Git uploads, and not used by these experiments. Deep ensembles, FD002 experiments, and operational deployment are outside the current scope.

## How it works

### Data and preparation

- The input is multi-sensor time-series data for 100 training engines and 100 official test engines.
- Six constant sensors are removed, leaving 15 sensor channels.
- Sensor values are standardized with a `StandardScaler` fitted on development training engines.
- Model inputs are rolling windows of 30 cycles. Training RUL values are capped at 125 cycles.
- The training data is split by engine: 80 development engines and 20 separate calibration engines. Phase 3 further splits the 80 development engines into 64 model-training engines and 16 validation engines.

### Phase 3 - baseline prediction

The saved PyTorch model maps a `(30, 15)` window through an LSTM with 64 units, dropout of 0.2, a 32-unit ReLU layer, and a single linear RUL output. Early stopping selected epoch 20; training stopped at epoch 30. The checkpoint is saved at `models/phase3/fd001_baseline_lstm.pt`.

### Phase 4 - uncertainty and maintenance-safety bounds

Fifty Monte Carlo Dropout passes estimate a prediction mean and a local spread for each input. Standard Split Conformal Prediction calibrates errors on 3,490 windows from the 20 held-out calibration engines. Adaptive Conformal Prediction divides the calibration errors by the estimated local spread before calculating its interval scale. A one-sided calibration error quantile also gives a lower RUL bound intended to be conservative against overprediction.

### Phase 5 - robustness experiments

The frozen model and Phase 4 quantiles are evaluated under deterministic, seeded simulations of sensor dropout, gradual sensor drift, stuck sensors, and operating-condition shifts. The model is not retrained and the intervals are not recalibrated on corrupted test data. These are controlled simulations, not measurements from real sensor failures.

### Phase 6 - maintenance and cost simulation

Lower bounds are mapped to three demonstration actions: normal monitoring, schedule inspection, or urgent maintenance review. A 30-cycle planning horizon and illustrative costs are used to compare reactive, point-prediction, and uncertainty-aware policies. They make trade-offs easy to discuss; they are not a validated airline cost model.

### Interactive dashboard

`app.py` provides engine selection and storytelling presets, prediction and interval comparisons, sensor trend plots, benchmark and robustness views, live simulated fault injection, and an adjustable fleet-cost simulator. It loads the saved model and artifacts; it does not retrain the LSTM.

## Main results

### Baseline model

On the 100 official test engines, the Phase 3 saved report records:

| Metric | Result |
|---|---:|
| MAE | 10.96 cycles |
| RMSE | 15.00 cycles |
| R-squared | 0.870 |

### Conformal uncertainty

| Method | Calibration value | Test coverage | Average width |
|---|---:|---:|---:|
| Standard 90% interval | 22.60-cycle residual quantile | 87% | 43.87 cycles |
| Adaptive 90% interval | 3.86 normalized residual quantile | 88% | 41.61 cycles |
| Standard 95% interval | 27.97-cycle residual quantile | 91% | 53.52 cycles |
| Adaptive 95% interval | 4.78 normalized residual quantile | 93% | 51.49 cycles |

For the low-RUL group (actual RUL <= 40 cycles), the Adaptive 90% average interval width was about **19.99 cycles**, compared with **40.48 cycles** for Standard 90%. These coverage figures are empirical results on this test set; they are not an exact target guarantee for every RUL group.

### Robustness and maintenance simulation

- Under 40% simulated sensor dropout, test RMSE rose to 23.09 cycles. Under severe simulated sensor drift, it rose to 46.38 cycles.
- MC Dropout uncertainty did **not** reliably warn of drift: mean estimated spread fell as drift severity increased even while prediction errors grew. This is an important limitation of the current uncertainty method.
- The 95% decision-aware lower bound had 92% safe coverage on the clean test set. It did **not** protect every engine: for Engine 67, the actual RUL was 77, the prediction was about 122.35, and the lower bound was about 101.18 cycles.
- Under the illustrative Phase 6 costs, Adaptive 90% maintenance cost INR 330,000 for the 100-engine fleet, compared with INR 540,000 for point-prediction triage and INR 2,500,000 for the reactive policy. These savings are specific to the chosen simulation assumptions and test set.

## Run the dashboard

Use Python 3.11 or later and run these commands from the project root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks environment activation, you can call the environment's Python directly after creating it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app expects the saved FD001 arrays, model/scaler, and Phase 3-6 results to be present in their existing project folders. For a fresh checkout, make sure those artifacts and the raw FD001 test file are available before launching it. The app does not need the local archive.

## Reproduce individual phases

From the project root, the phase scripts are:

```powershell
python .\src\preprocessing.py
python .\src\train_lstm_phase3.py
python .\src\phase4_conformal.py
python .\src\phase5_robustness_testing.py
python .\src\phase6_maintenance_system.py
```

The first two commands regenerate preprocessing/model artifacts; in particular, running the Phase 3 script retrains and replaces its checkpoint. The later scripts consume preceding saved outputs and write results under `results/phase4/`, `results/phase5/`, and `results/phase6/`. Run them only when you intend to regenerate those outputs. The Streamlit dashboard itself only loads saved artifacts and performs live inference for the selected simulated fault.

## Repository structure

```text
app.py                              Streamlit demonstration dashboard
src/preprocessing.py               FD001 preprocessing and window generation
src/train_lstm_phase3.py           PyTorch baseline LSTM training
src/phase4_conformal.py            Conformal intervals and safety bounds
src/phase5_robustness_testing.py   Simulated fault and shift experiments
src/phase6_maintenance_system.py   Maintenance triage and cost simulation
data/processed/                    Saved arrays, targets, and split metadata
models/                             Saved model checkpoint and scaler
results/                            Phase 1-6 metrics, tables, and plots
Dataset(CMAPSS)/                    NASA C-MAPSS dataset files
notebooks/                          Exploration and preprocessing notebooks
archive/                            Local-only archive; excluded from Git uploads
```

The current scripts use the raw FD001 files in `Dataset(CMAPSS)/`, processed arrays in `data/processed/`, and active reports in `results/`. Older subset data and prepared outputs are kept in a local archive folder, but are not required to run the current dashboard or reproduce the FD001 phases. The archive is excluded from Git uploads by `.gitignore`.

## Important limitations

- The calibration windows overlap in time and come from only 20 engines. Treating 3,490 windows as independent can overstate the strength of the usual Split Conformal coverage guarantee. Test coverage is reported empirically at engine level on 100 engines.
- The test set is small, so percentages can move noticeably with only a few engines.
- Sensor faults and operating shifts are synthetic. They do not represent every field failure mode.
- The lower safety bound can still sit above the true RUL for an individual engine, as the Engine 67 example shows. It must not be treated as a certified safety mechanism.
- The Phase 6 costs and action thresholds are proposed demonstration parameters for academic simulation, not certified aviation maintenance standards.
- This project is for education and research. It is not designed or approved for real aircraft maintenance decisions.

## Data, attribution, and licensing

The experiments use NASA C-MAPSS turbofan simulation data. Cite the NASA dataset source in reports and check the dataset's applicable terms before redistributing raw data. No project license file is currently included; add a license before granting permissions for others to reuse the code.
