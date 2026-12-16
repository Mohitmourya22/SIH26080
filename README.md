# Aware AI: Monsoon Rainfall Post-Processing

<p align="center">
  <strong>SIH26080 | Ministry of Earth Sciences, Government of India</strong>
</p>

A weather-intelligence prototype for post-processing monsoon rainfall forecasts across Maharashtra. This project converts Numerical Weather Prediction (NWP) output and meteorological variables into district-level corrected rainfall forecasts, heavy-rain risk probabilities, monsoon regime detection, and Red/Yellow/Green disaster alerts.

The interactive dashboard is built with **Streamlit**, while model training uses **scikit-learn** and **XGBoost**.

## Highlights

- Fetches and aggregates daily weather data for 10 Maharashtra districts
- Detects monsoon regimes with a K-Means clustering model
- Corrects raw rainfall forecasts using XGBoost
- Estimates heavy-rainfall probability using a balanced Random Forest classifier
- Displays district-level results on an interactive Maharashtra map
- Raises Green, Yellow, or Red alerts for each selected district
- Reports held-out RMSE, MAE, POD, FAR and classifier quality metrics
- Provides a Streamlit dashboard for interactive what-if analysis

## System Overview

```text
Open-Meteo Reanalysis Data
        |
        v
fetch.py
Daily district dataset + CAPE proxy + rainfall anomaly + regime
        |
        v
weather_data.csv (6,100 rows)
        |
        v
train2.py
        |-- K-Means + StandardScaler -> monsoon regime
        |-- XGBRegressor -> corrected rainfall
        `-- Balanced RandomForestClassifier -> heavy-rain probability
        |
        v
models/*.pkl
        |
        v
app.py / Streamlit dashboard
District controls + forecast correction + alerts + spatial map
```

## Monsoon Regimes

The clustering pipeline uses standardized weather variables and maps three clusters to interpretable monsoon labels:

- **Break** — relatively drier or weaker monsoon conditions
- **Active** — normal active monsoon conditions
- **Depression** — wetter conditions associated with higher anomaly and wind activity

## Forecast & Risk Logic

| Component | Method | Purpose |
|---|---|---|
| Weather dataset | Open-Meteo archive API | Daily meteorological observations for 10 districts |
| Regime detection | K-Means (3 clusters) | Classify weather conditions as Break, Active, or Depression |
| Rainfall correction | XGBoost Regressor | Reduce bias in raw NWP rainfall forecasts |
| Heavy-rain risk | Balanced Random Forest | Predict probability of rainfall >= 64.5 mm |
| Alerting | Probability thresholds | Green: low, Yellow: >=30%, Red: >=60% |
| Dashboard | Streamlit + Plotly | Interactive forecast controls and Maharashtra map |

## Heavy-Rain Alerts

- **Green:** no immediate severe rainfall threat
- **Yellow:** moderate chance of intense localized rainfall
- **Red:** extreme heavy-rainfall probability likely with flood or waterlogging risk

> Alerts are prototype decision-support outputs and must not replace official IMD or MoES forecasts and advisories.

## Dataset

The repository includes `weather_data.csv` with **6,100 daily records** across **10 districts** and five monsoon seasons (2020–2024).

| District | Latitude | Longitude |
|---|---:|---:|
| Mumbai | 19.0760 | 72.8777 |
| Thane | 19.2183 | 72.9781 |
| Ratnagiri | 16.9902 | 73.3120 |
| Sindhudurg | 16.1264 | 73.6934 |
| Pune | 18.5204 | 73.8567 |
| Satara | 17.6805 | 74.0183 |
| Kolhapur | 16.7050 | 74.2433 |
| Chhatrapati Sambhajinagar | 19.8762 | 75.3433 |
| Nanded | 19.1383 | 77.3210 |
| Nagpur | 21.1458 | 79.0882 |

Key dataset fields include temperature, humidity, dew point, pressure, wind, cloud cover, precipitation probability, CAPE proxy, total column water vapour, previous rainfall, rainfall anomaly, regime, raw forecast and observed rainfall.

## Repository Structure

```text
Mohitmourya22-SIH26080/
├── app.py                 # Streamlit dashboard
├── fetch.py               # Weather data collection and preprocessing
├── train2.py              # Regime clustering and model training
├── inspect_model.py       # Inspect saved features, clusters and XGBoost importance
├── weather_data.csv       # Generated Maharashtra weather dataset
├── requirements.txt       # Python dependencies
├── .gitignore
└── models/
    ├── scaler.pkl
    ├── kmeans.pkl
    ├── regime_names.pkl
    ├── xgb.pkl
    ├── rf.pkl
    ├── cluster_features.pkl
    ├── features.pkl
    ├── heavy_rain_features.pkl
    ├── eval_metrics.pkl
    └── classifier_metrics.pkl
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Mohitmourya22/Mohitmourya22-SIH26080.git
cd Mohitmourya22/Mohitmourya22-SIH26080
```

The repository folder name may differ if you use an existing clone. Replace `Mohitmourya22/Mohitmourya22-SIH26080` with the path you cloned.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the dataset (optional)

The repository already includes `weather_data.csv`, but you can refresh it with live historical archive data:

```bash
python fetch.py
```

This script requests 2020–2024 monsoon-season data for 10 districts. Network availability and Open-Meteo API limits may affect a full refresh.

### 5. Train or retrain the models

```bash
python train2.py
```

This creates/updates the complete set of `.pkl` artifacts inside `models/`.

### 6. Launch the dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Keep the Streamlit App Awake

Streamlit exposes a built-in health endpoint at `/_stcore/health`; no custom route or background thread is needed. Replace the example with your deployed app's base URL (do not include a path):

```bash
APP_URL="https://your-app-name.streamlit.app"
curl --fail --silent --show-error --output /dev/null \
  --write-out 'HTTP %{http_code}\n' \
  "${APP_URL%/}/_stcore/health"
```

A healthy response prints `HTTP 200`. The same URL can be used as the target in an uptime monitor.

The workflow at `.github/workflows/keep-alive.yml` requests that endpoint on a `*/14 * * * *` schedule and also supports manual runs. To configure it:

1. In the repository, open **Settings → Secrets and variables → Actions → New repository secret**.
2. Name the secret `STREAMLIT_APP_URL` and set its value to the app's base URL, for example `https://your-app-name.streamlit.app`.
3. After the workflow is on the default branch, open **Actions → Streamlit keep-alive**. Select **Run workflow** to test it; scheduled and manual run results appear there. A successful check reports HTTP 200.

For manual runs, you can instead enter the app URL in the **app_url** workflow input. That input overrides `STREAMLIT_APP_URL` when both are supplied. The workflow also accepts `STREAMLIT_APP_URL` as a repository variable, but a secret is recommended for environment-specific configuration. If no URL is configured, the workflow completes with setup guidance instead of failing.

GitHub's scheduled workflows are best-effort and may be delayed during high load. `*/14` runs at minute 0, 14, 28, 42, and 56 of each hour, so the gap across the hour boundary is 4 minutes; it is not a guaranteed wall-clock 14-minute timer.

**Alternative:** create a free HTTP(s) monitor in a service such as UptimeRobot and monitor `https://your-app-name.streamlit.app/_stcore/health`. Free-plan intervals and limits can change, so check the provider's current offering. Review your hosting platform's terms before using periodic requests to prevent sleeping; some platforms prohibit keep-alive traffic or still sleep regardless. A ping may trigger a cold start, and neither GitHub Actions nor an uptime monitor guarantees the app stays warm or avoids startup delay.

## Inspect Saved Models

After generating the models, run:

```bash
python inspect_model.py
```

It prints saved feature names, cluster information and XGBoost feature importances.

## Verification Approach

Training uses a **per-district, time-aware 80/20 holdout** rather than a random split. Each district's own dates are divided so the test period is in the future relative to its training period.

Reported verification includes:

- RMSE and MAE for raw versus corrected rainfall forecasts
- Probability of Detection (POD) for heavy-rain events at 64.5 mm
- False Alarm Ratio (FAR)
- Precision, recall, F1 score and ROC-AUC for the balanced heavy-rain classifier

## Known Limitations

- The application uses historical/reanalysis-based data and simulated raw NWP bias, not a live operational forecast feed.
- District locations are coarse representative points rather than high-resolution station grids.
- The map's displayed correction is an interactive prototype and is not a fully calibrated operational prediction system.
- Heavy-rain alert thresholds and color bands should be reviewed against official forecast criteria before real deployment.

## Tech Stack

- Python
- Streamlit
- pandas and NumPy
- scikit-learn
- XGBoost
- Joblib
- Plotly
- Open-Meteo Archive API

## Contributing

Issues and pull requests are welcome for improvements such as live NWP integration, station-level validation, additional Maharashtra districts, model calibration, and dashboard enhancements.
