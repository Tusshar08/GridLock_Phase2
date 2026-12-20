# RoadGuard AI

Streamlit dashboard for traffic event response planning. For a new traffic report it predicts the chance of a road closure and the expected clearance time, then suggests a field response plan, shows similar past incidents and a city hotspot heatmap.

## Features

- Road-closure probability and clearance-time band (short / medium / long / very long).
- Overall risk score with manpower, barricading, diversion, control-room and equipment suggestions.
- Similar past incidents.
- Interactive Mappls hotspot heatmap with zoom, fit and jump-to-latest-event controls.

## Model Performance

Chronological split (70% train / 15% validation / 15% most recent events as test). Scores are on the test window.

| Model | Metric | Previous | Current |
|---|---|---|---|
| Road closure (CatBoost) | ROC-AUC | 0.855 | **0.889** |
| | PR-AUC (8% positive class) | 0.483 | **0.631** |
| | F1 / recall | n/a | 0.61 / 0.71 |
| Clearance band (LightGBM + XGBoost + CatBoost blend) | Log-loss | 1.204 | **1.122** |
| | Accuracy / macro-F1 | 0.467 / 0.425 | 0.461 / 0.404 |
| | Within one band | n/a | 0.749 |

Compared: LightGBM, XGBoost, CatBoost and weighted blends. A TF-IDF model over the event descriptions was also tested; it improved validation but not test, so it is not used.

## Repository Layout

```text
app/
  streamlit_app.py                       # dashboard and hotspot map
  pipeline_engine.py                     # loads models, runs the prediction workflow
  model_components.py                    # model wrappers used by the notebooks and the app
  hotspot_analytics.py                   # hotspot scores and heatmap points
  risk_scoring_recommendation_engine.py  # risk score and response plan
  similarity_incident_retrieval.py       # similar incident lookup
data/                                    # source event data
notebooks/                               # EDA, features, Model 1, Model 2 (run in this order)
outputs/
  features/                              # feature tables (feature-engineering notebook)
  model_road_closure/                    # Model 1 bundle, predictions, Model 2 handoff
  model_duration_band/                   # Model 2 bundle, test predictions, app history table
```

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

`requirements-dev.txt` adds the notebook tools (optuna, shap, plots).

## Mappls Key

The hotspot map needs a Mappls key.

1. In the Mappls console, create a web application.
2. Allowed domains: `localhost` and your Streamlit app domain, e.g. `roadguard-ai.streamlit.app`. Leave IP empty.
3. Copy the static key from the application's credentials.
4. Create `.streamlit/secrets.toml` (git-ignored) and paste it:

```toml
MAPPLS_STATIC_KEY = "your-key"
```

`CLIENT_ID` / `CLIENT_SECRET` also work if your account provides them.

If the key is missing or rejected, the Hotspot View shows the reason.

## Run

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501. If the folder was moved and you get `Fatal error in launcher`, use `python -m streamlit run app/streamlit_app.py`.

## Retrain

Install `requirements-dev.txt`, then run the notebooks top to bottom in this order:

1. `notebooks/EDA/01_eda_astram_event_data.ipynb` (analysis only, writes nothing)
2. `notebooks/feature_engineering/01_feature_engineering_astram_event_data_v1.ipynb` → `outputs/features/*.csv`
3. `notebooks/model1/model_road_closure.ipynb` → `outputs/model_road_closure/` (bundle, predictions, Model 2 handoff)
4. `notebooks/model2/model_duration_band.ipynb` → `outputs/model_duration_band/` (bundle, test predictions, history table)

The final section of each model notebook trains and saves the model the app uses.

## Deploy (Streamlit Community Cloud)

1. Push to GitHub. Make sure `.streamlit/secrets.toml` is not committed.
2. On https://share.streamlit.io: **Create app**, choose the repo and branch, main file `app/streamlit_app.py`, and an App URL such as `roadguard-ai`.
3. **Advanced settings**: Python 3.12, and paste your `secrets.toml` contents into **Secrets**.
4. Deploy, then add the app domain to your Mappls application.

New commits to the branch redeploy automatically.
