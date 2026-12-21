# RoadGuard AI

Streamlit dashboard for traffic event response planning. For a new traffic report it predicts the chance of a road closure and the expected clearance time, then suggests a field response plan, shows similar past incidents and a city hotspot heatmap.

**Live app:** https://roadguarda1.streamlit.app/

## Features

- Road-closure probability and clearance-time band (short / medium / long / very long).
- Overall risk score with manpower, barricading, diversion, control-room and equipment suggestions.
- Similar past incidents.
- Interactive Mappls hotspot heatmap with zoom, fit and jump-to-latest-event controls.

## Model Performance

Chronological split (70% train / 15% validation / 15% most recent events as test). Scores are on the test window.

| Model | Metric | Score |
|---|---|---|
| Road closure (CatBoost) | ROC-AUC | 0.889 |
| | PR-AUC (8% positive class) | 0.631 |
| | F1 / recall | 0.61 / 0.71 |
| Clearance band (LightGBM + XGBoost + CatBoost blend) | Log-loss | 1.122 |
| | Accuracy / macro-F1 | 0.461 / 0.404 |
| | Within one band | 0.749 |

Compared: LightGBM, XGBoost, CatBoost and weighted blends. A TF-IDF model over the event descriptions and an ordinal (ordered-band) model were also tested; neither improved the test window, so they are not used.

## Using the App

Open https://roadguarda1.streamlit.app/ in a browser (or run it locally, see below). The page has two tabs.

**Response plan**

1. On the left, describe the event: what happened, where, and when.
2. Choose **Get response plan**.
3. The right side then shows:
   - **Overall risk** and the risk score, with the chance of a road closure, expected clearance time, how reliable the estimate is, and past activity in the area.
   - **Field plan**: people to send, barricading, diversion, control-room updates and equipment.
   - **First steps**: what to do first, in order.
   - **Similar past events**, and a button to download the plan as CSV.

**Hotspot map**

- **Events to show** sets how many past events are drawn on the heatmap; **Causes** and **Corridors** filter it.
- Map controls: **+** / **−** to zoom, **Fit** to show all events, **Latest event** to jump to the event you just reported (the blue pulsing dot). Click a dark dot for event details.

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
.streamlit/config.toml                   # app theme (colours, font)
outputs/
  features/                              # feature tables (feature-engineering notebook)
  model_road_closure/                    # Model 1 bundle, predictions, Model 2 handoff
  model_duration_band/                   # Model 2 bundle, test predictions, app history table
```

## Run Locally

Requires Python 3.12+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

The hotspot map needs a Mappls static key. Create a web application in the Mappls console, copy its static key, and put it in `.streamlit/secrets.toml` (git-ignored):

```toml
MAPPLS_STATIC_KEY = "your-key"
```

Start the app:

```bash
streamlit run app/streamlit_app.py
```

If the key is missing or rejected, the Hotspot map tab shows the reason.

## Retrain

Install `requirements-dev.txt`, then run the notebooks top to bottom in this order:

1. `notebooks/EDA/01_eda_astram_event_data.ipynb` (analysis only, writes nothing)
2. `notebooks/feature_engineering/01_feature_engineering_astram_event_data_v1.ipynb` → `outputs/features/*.csv`
3. `notebooks/model1/model_road_closure.ipynb` → `outputs/model_road_closure/` (bundle, predictions, Model 2 handoff)
4. `notebooks/model2/model_duration_band.ipynb` → `outputs/model_duration_band/` (bundle, test predictions, history table)

The final section of each model notebook trains and saves the model the app uses.
