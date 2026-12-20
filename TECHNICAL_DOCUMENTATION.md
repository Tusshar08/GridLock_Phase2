# RoadGuard AI Technical Documentation

## Project Description

RoadGuard AI is an AI-assisted traffic incident response system designed to help traffic operations teams assess live road events and decide the first field response quickly. The application combines historical traffic-event data, road-closure prediction, duration-band prediction, hotspot analytics, and similar-incident retrieval into a Streamlit dashboard that is easy for non-technical operators to use.

The core idea is simple: when a new event is reported, RoadGuard AI estimates the chance that the event will require a road closure, predicts the likely clearance-time band, identifies whether the location is historically high-risk, retrieves similar past incidents, and converts those signals into a recommended operational response plan.

## Problem Statement

RoadGuard AI addresses the problem statement direction: how can historical and real-time data be used to forecast event-related traffic impact and recommend optimal manpower, barricading, and diversion plans?

The operational challenge is event-driven congestion across both planned and unplanned situations. Political rallies, festivals, sports events, construction activities, vehicle breakdowns, accidents, tree falls, waterlogging, and sudden public gatherings can create localized traffic breakdowns with very little reaction time.

Today this is difficult because:

- Event impact is not quantified in advance.
- Resource deployment is often experience-driven.
- Field teams may not have a consistent way to compare the current event with historical incidents.
- Post-event learning is usually not built into the daily response workflow.

Traffic control teams therefore need a decision-support system that can estimate likely congestion impact, highlight high-risk locations, and recommend the first response plan before conditions escalate.

RoadGuard AI addresses this by providing:

- A closure-risk estimate for newly reported traffic events.
- A clearance-time estimate for operational planning.
- Hotspot awareness for historically sensitive areas.
- Similar past incidents to support decision-making.
- A field-ready response plan with manpower, barricading, diversion, equipment, and control-room guidance.

## Solution Overview

RoadGuard AI is built as a two-model workflow supported by analytics and retrieval layers.

1. Model 1 predicts whether a road closure is likely.
2. Model 2 predicts the expected clearance-time band using event features and the Model 1 closure signal.
3. Hotspot analytics score locations based on historical event density, closure rates, and long-duration events.
4. Similarity retrieval finds past incidents that resemble the current event.
5. The recommendation engine converts model and hotspot signals into an operational response plan.

The final system is exposed through a Streamlit dashboard named RoadGuard AI.

## Key Capabilities

- Live traffic event intake through operator-friendly fields.
- Road-closure probability and closure/no-closure decision.
- Expected clearance-time band prediction.
- Risk score and risk level assignment.
- Recommended field plan in tabular format.
- Priority actions displayed as horizontal action cards.
- Similar past events table.
- Hotspot map for city-wide attention areas.
- Optional Mappls integration with OAuth-based token generation.
- Deployment on Streamlit Community Cloud.

## Repository Structure

```text
app/
  model_components.py                      # Model wrappers shared by training and the app
  streamlit_app.py
  pipeline_engine.py
  hotspot_analytics.py
  risk_scoring_recommendation_engine.py
  similarity_incident_retrieval.py

data/
  Astram event data_anonymized - Astram event data_anonymizedb40ac87.csv

notebooks/
  EDA/
  feature_engineering/
  model1/
  model2/

outputs/
  features/
  model_road_closure/
  model_duration_band/

README.md
requirements.txt
requirements-dev.txt
```

## System Architecture

```mermaid
flowchart LR
    A["New traffic event input"] --> B["Input sanitation and feature construction"]
    B --> C["Model 1: road-closure prediction"]
    C --> D["Model 2: clearance-time prediction"]
    D --> E["Hotspot analytics"]
    E --> F["Risk scoring and response recommendation"]
    F --> G["Similar incident retrieval"]
    G --> H["RoadGuard AI dashboard"]
```

## Data Pipeline

The project starts from anonymized historical traffic event data. The feature-engineering notebooks transform the raw event data into leakage-safe model-ready datasets.

Important data preparation steps include:

- Timestamp parsing.
- Incident duration calculation.
- Report-lag calculation.
- Invalid duration filtering for duration modeling.
- Location-based feature creation.
- Time-of-day, weekday, month, and peak-period features.
- Text-derived incident flags.
- Event-cause, corridor, zone, junction, police-station, and vehicle-type encoding.
- Leakage policy enforcement to exclude post-incident fields from prediction inputs.

The main kept feature outputs are:

```text
outputs/features/road_closure_features_v1.csv
outputs/features/duration_base_features_v1.csv
```

## Leakage-Safe Design

The project explicitly avoids using fields that would only be known after an event has progressed or closed. This is important because the app is intended for live operational use, not only offline backtesting.

Excluded or avoided leakage sources include:

- Closure confirmation after the event.
- Actual duration as an input feature.
- Post-hoc resolution fields.
- After-the-fact reports that would not be available at event creation time.

The output feature tables are designed to represent what an operator could reasonably know when the incident is first reported.

## Model 1: Road-Closure Prediction

Model 1 predicts the probability that a new event will require a road closure.

Current production artifact:

```text
outputs/model_road_closure/model1_inference_bundle.pkl
```

The bundle is produced by the final section of `notebooks/model1/model_road_closure.ipynb`, which compares LightGBM, XGBoost and CatBoost (plus weighted blends) on a chronological 70/15/15 split and selects by validation PR-AUC. The selected model is then refit on all data with the early-stopped iteration count.

Current bundle details:

- Selected model: CatBoost with native categorical handling (no one-hot encoding, unseen categories are safe).
- Model input columns: `91` (raw feature row; wrapper class `TabularGBM` in `app/model_components.py`).
- Operational threshold: approximately `0.138` (maximises F1 on validation; the positive class is about 8% of events).

Held-out test window (most recent 15% of events):

| Metric | Previous bundle | Current |
|---|---|---|
| ROC-AUC | 0.855 | 0.889 |
| PR-AUC | 0.483 | 0.631 |
| F1 / precision / recall | n/a | 0.614 / 0.541 / 0.709 |
| Balanced accuracy | n/a | 0.804 |

Model 1 output:

```text
road_closure_probability
road_closure_label
model1_threshold
model_source
```

The closure probability is passed forward into Model 2 and the recommendation engine.

## Model 2: Clearance-Time Prediction

Model 2 predicts the likely clearance-time band for the event.

Current production artifact:

```text
outputs/model_duration_band/model2_duration_band_inference_bundle.pkl
```

The model predicts one of the following duration bands:

- `short`
- `medium`
- `long`
- `very_long`

The Model 2 bundle (produced by the final section of `notebooks/model2/model_duration_band.ipynb`) includes:

- Model input columns (157, including the time-aware `past_duration_*` history statistics and the Model 1 closure probability).
- Class order.
- Trained components: an equal-weight blend of LightGBM, LightGBM with sqrt-balanced class weights, XGBoost and CatBoost (both class-weighted).
- Per-class probability multipliers tuned for macro-F1 on validation.

Model 2 receives the live feature row plus the Model 1 road-closure probability. This allows the duration estimate to account for whether the event is likely to become a closure event.

Held-out test window: accuracy 0.461, macro-F1 0.404, log-loss 1.122 (previous bundle: 0.467 / 0.425 / 1.204), and 74.9% of predictions within one band of the truth. Clearance time is hard to predict from report-time information alone (some events stay open for days in the source system). A TF-IDF model over the event descriptions was tested: it improved validation but not the test window, so it is not used.

Model 2 output:

```text
predicted_duration_band
prediction_confidence
prob_short
prob_medium
prob_long
prob_very_long
```

## Hotspot Analytics

Hotspot analytics identify high-attention areas based on historical incidents. The logic groups events by:

- Corridor.
- Junction.
- Police station.

It then computes:

- Total events.
- Closure events.
- Closure rate.
- Long-duration event count.
- Accident count.
- Breakdown count.
- Waterlogging count.
- Hotspot score.
- Hotspot level.

The hotspot score is used in the dashboard and the response recommendation logic to highlight areas that may need faster attention.

## Similar Incident Retrieval

The similarity layer helps operators understand how similar incidents behaved historically.

It uses:

- Structured features such as location, time, report lag, and closure probability.
- Lightweight text-derived features from the event description.
- Standard scaling.
- PCA for text-derived numeric signals where useful.
- Nearest-neighbor retrieval using cosine distance.

The dashboard displays similar past incidents with fields such as:

- Time.
- Cause.
- Corridor.
- Police station.
- Junction.
- Zone.
- Clearance-time band.
- Risk level.
- Risk score.

## Recommendation Engine

The recommendation engine turns model outputs and hotspot signals into operational guidance.

It produces:

- Overall risk score.
- Risk level.
- Confidence bucket.
- Manpower recommendation.
- Barricading recommendation.
- Diversion guidance.
- Control-room update guidance.
- Equipment list.
- Agency alerts.
- Primary trigger reason.

The dashboard presents this as:

- Situation Snapshot.
- Recommended Field Plan.
- Priority Actions.
- Similar Past Events.
- Hotspot View.

## Application Workflow

1. Operator opens RoadGuard AI.
2. Operator enters event details such as cause, corridor, police station, junction, zone, coordinates, vehicle type, and description.
3. The app sanitizes and normalizes the input.
4. A feature row is built from the best matching historical template and live input values.
5. Model 1 predicts road-closure probability.
6. Model 2 predicts clearance-time band.
7. Hotspot analytics score the location context.
8. Recommendation logic generates a field plan.
9. Similar incidents are retrieved.
10. The dashboard displays the response plan and hotspot view.

## Dashboard UX

The current dashboard is designed for operational users rather than data scientists.

Main screens:

- `Response Plan`: event input, risk summary, recommended plan, priority actions, and similar past incidents.
- `Hotspot View`: map-based attention view for historical and live event context.

Technical labels were replaced with operational language. For example:

- `event_type` becomes `Event type`.
- `veh_type` becomes `Vehicle type`.
- `predicted_duration_band` becomes `Expected Clearance Time`.
- `road_closure_probability` becomes `Chance of Road Closure`.

## Mappls Integration

RoadGuard AI supports Mappls for map and heatmap rendering.

Credentials can be provided through either:

- Streamlit secrets in `.streamlit/secrets.toml`.
- Streamlit Cloud app Secrets in production.

Supported values:

```text
CLIENT_ID
CLIENT_SECRET
MAPPLS_STATIC_KEY
MAPPLS_ACCESS_TOKEN
```

`MAPPLS_STATIC_KEY` is the usual option. If `CLIENT_ID` and `CLIENT_SECRET` are set, the app generates an OAuth token from them first, then falls back to the static key. The Hotspot View shows whether the key was accepted.

If the key is missing, the Hotspot View shows an error instead of the map. If Mappls does not accept the key within 9 seconds, the map shows the reason in its top-left corner. The heatmap uses Mappls' native HeatmapLayer, so it stays aligned while zooming and panning.

## Deployment

Recommended host: **Streamlit Community Cloud** (free, enough memory for the models, which need roughly 400–550 MB).

- Main file path: `app/streamlit_app.py`
- Python: 3.12 or newer (pinned packages in `requirements.txt` require it; the model bundles are pickled, so versions must match training).
- Secrets (App settings → Secrets), same TOML as the local `.streamlit/secrets.toml`:

```toml
CLIENT_ID = "..."
CLIENT_SECRET = "..."
MAPPLS_STATIC_KEY = ""
```

- Add the app domain (e.g. `roadguard-ai.streamlit.app`) to the Mappls application's allowed domains. Leave the Mappls IP whitelist empty, since Streamlit Cloud has no fixed outbound IP.

## Local Setup

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt        # app
pip install -r requirements-dev.txt    # optional notebook tools
```

Run the app:

```bash
streamlit run app/streamlit_app.py
```

Or:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## Key Technical Files

```text
app/streamlit_app.py
```

Defines the RoadGuard AI dashboard, input form, Mappls integration, response-plan UI, hotspot view, and deployment-friendly secret loading.

```text
app/pipeline_engine.py
```

Coordinates the complete prediction workflow, including input sanitation, feature-row construction, model loading, Model 1 prediction, Model 2 prediction, scoring, and similar-incident lookup.

```text
app/risk_scoring_recommendation_engine.py
```

Builds response plans and risk scoring logic.

```text
app/hotspot_analytics.py
```

Builds hotspot summaries and map heat points.

```text
app/similarity_incident_retrieval.py
```

Builds the retrieval index and queries similar incidents.

## Future Enhancements

### Continuous Learning Pipeline

Implement an automated feedback loop to periodically retrain prediction models using newly recorded traffic events. This would allow RoadGuard AI to continuously adapt to evolving traffic patterns, changing road networks, seasonal event behavior, and updated field-response practices.

### Mini LLM-Based Decision Assistant

Integrate a lightweight multilingual LLM to generate real-time operational summaries, explain AI recommendations in natural language, and provide bilingual English-Kannada traffic advisories for field officers and public information dissemination.

### Traffic Signal Integration

Integrate adaptive traffic signal control systems to dynamically optimize signal timings based on predicted congestion severity and recommended diversion strategies. This would connect RoadGuard AI recommendations directly with signal operations for faster corridor-level response.

### Incident Feedback and Post-Event Learning

Capture actual field outcomes such as clearance time, manpower used, diversion effectiveness, and escalation status after each event. This would create a practical post-event learning loop and improve future recommendations.

### Control-Room and Field-Team Integrations

Add integrations with control-room alerting tools, field-officer mobile workflows, and agency coordination channels so that recommendations can be shared directly with the teams responsible for execution.

## Impact

RoadGuard AI helps traffic teams move from reactive incident handling to data-supported response planning. It reduces the time needed to assess an event, gives operators historical context, highlights hotspot risk, and converts model predictions into field-ready actions.

The project is designed to be practical: it uses live-style leakage-safe inputs, deployable model artifacts, and an operator-friendly dashboard that can run locally or on Streamlit Community Cloud.
