# ✈️ Flight Delay Prediction — ML + FastAPI + Streamlit

Predicts whether a 2015 US domestic flight arrives **more than 15 minutes late**
(classification) and **by how many minutes** (regression), using the BTS 2015
flights dataset (5.8M rows) enriched with daily airport weather.

## 🚀 Live demo
https://flight-delay-prediction-nh5x2hmmgebahprxeqdckt.streamlit.app
Example output: 86.5% delay probability · 26.8 min expected delay · risk = High

## 📊 Results (holdout test set: 1,142,802 flights, stratified 80/20, seed 42)
| Model | Task | Metric | Score |
|---|---|---|---|
| XGBoost | Classification | ROC-AUC | **0.7542** |
| XGBoost | Classification | Precision / Recall / F1 @0.5 | 0.3336 / 0.6626 / 0.4437 |
| LightGBM | Classification | ROC-AUC | 0.7317 |
| XGBoost | Regression | MAE / RMSE | **18.86 / 35.87 min** |
| LightGBM | Regression | MAE / RMSE | 19.42 / 36.60 min |
| ONNX vs XGBoost | Parity check (200k rows) | max diff | 4.17e-07 |

Confusion matrix @0.5: TN 667,151 · FP 270,951 · FN 69,073 · TP 135,627
Risk bands: Low < 0.30 ≤ Medium < 0.60 ≤ High · 23 features · scale_pos_weight = 4.58

## 🧠 Approach
- Targets: ARRIVAL_DELAY > 15 (classification), ARRIVAL_DELAY minutes (regression)
- 23 features; all post-flight/leakage columns explicitly dropped
- Daily airport traffic counts (origin departures, destination arrivals per day)
- Weather from Open-Meteo archive for top-30 airports (62.3% of flights covered)
- XGBoost vs LightGBM compared; best model exported to ONNX and verified

## 🗂 Structure
- `src/` — pipeline: preprocess → weather → merge → features → train → evaluate → predict → lookups → ONNX export/check
- `api/main.py` — FastAPI: /health, /predict, /predict/batch, /model/info, /risk-bands
- `dashboard/app.py` — Streamlit UI (API mode or standalone mode)
- `models/` — trained models, metrics.json, feature_list.json, ONNX
- `docs/` — project report, viva Q&A, PPT outline, progress tracker, figures
- `tests/check_data.py` — data sanity checks

## ⚙️ Setup (Windows 10, PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# put your kaggle.json (Kaggle API token) in the project root — it is gitignored
# download data: python -m kaggle datasets download ... → place flights.csv in data\raw\