from __future__ import annotations

import html
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from pipeline_engine import build_heatmap_points, run_full_pipeline, run_live_event_workflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BAND_HOURS = {"short": "up to 1 hour", "medium": "1 to 4 hours", "long": "4 to 24 hours", "very long": "more than a day"}

st.set_page_config(page_title="RoadGuard AI", page_icon=":material/traffic:", layout="wide")

APP_CSS = """
<style>
  :root {
    --rg-bg: #EEF1F2; --rg-panel: #FFFFFF; --rg-ink: #1D2731; --rg-muted: #56636D; --rg-line: #CBD3D8;
    --rg-blue: #1B4F9C; --rg-low: #2F7D5B; --rg-medium: #9A6F00; --rg-high: #C2501A; --rg-critical: #A8201A;
  }
  .block-container { padding-top: 2rem; max-width: 1280px; }
  [data-testid="stHeaderActionElements"] { display: none; }
  .stApp button { transition: background-color .15s ease, transform .08s ease; }
  .stApp button:active { transform: translateY(1px); }
  @media (prefers-reduced-motion: reduce) { .stApp button { transition: none; } .stApp button:active { transform: none; } }
  .stApp .rg-head { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
  .stApp .rg-head h1 { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.01em; margin: 0; padding: 0; color: var(--rg-ink); line-height: 1.1; }
  .stApp .rg-head p { margin: 2px 0 0; color: var(--rg-muted); font-size: 0.95rem; }
  .stApp .rg-mark { flex: none; width: 44px; height: 44px; }
  .stApp .rg-group { font-weight: 700; font-size: 0.95rem; color: var(--rg-ink); margin: 6px 0 2px; }
  .stApp .rg-empty { border: 1px dashed var(--rg-line); border-radius: 6px; padding: 28px 24px; color: var(--rg-muted); background: var(--rg-panel); }
  .stApp .rg-empty strong { display: block; color: var(--rg-ink); font-size: 1.05rem; margin-bottom: 6px; }
  .stApp .rg-empty ul { margin: 10px 0 0; padding-left: 18px; }

  .stApp .rg-plate { display: block; background: var(--rg-panel); border: 1px solid var(--rg-line); border-radius: 6px; overflow: hidden; }
  .stApp .rg-stripe { height: 12px; background: repeating-linear-gradient(135deg, var(--rg-risk) 0 14px, #FFFFFF 14px 28px); border-bottom: 1px solid var(--rg-line); }
  .stApp .rg-plate-body { padding: 18px 22px 20px; }
  .stApp .rg-verdict { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
  .stApp .rg-level { padding: 0; margin: 0 !important; font-size: 2.6rem; font-weight: 800; line-height: 1; color: var(--rg-risk); letter-spacing: -0.02em; }
  .stApp .rg-level span { display: block; font-size: 0.95rem; font-weight: 600; color: var(--rg-muted); letter-spacing: 0; margin-bottom: 6px; }
  .stApp .rg-score { margin: 0; font-size: 2rem; font-weight: 800; color: var(--rg-ink); font-variant-numeric: tabular-nums; }
  .stApp .rg-score small { font-size: 1rem; font-weight: 600; color: var(--rg-muted); }
  .stApp .rg-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 14px 24px; margin: 18px 0 0; padding-top: 16px; border-top: 1px solid var(--rg-line); }
  .stApp .rg-facts dt { font-size: 0.85rem; color: var(--rg-muted); margin: 0; }
  .stApp .rg-facts dd { margin: 2px 0 0; font-size: 1.15rem; font-weight: 700; color: var(--rg-ink); font-variant-numeric: tabular-nums; }
  .stApp .rg-facts dd small { display: block; font-size: 0.85rem; font-weight: 400; color: var(--rg-muted); }
  .stApp .rg-bar { height: 6px; background: #E3E8EB; border-radius: 3px; margin-top: 6px; overflow: hidden; }
  .stApp .rg-bar i { display: block; height: 100%; background: var(--rg-blue); }

  .stApp .rg-section { text-wrap: balance; padding: 0; font-size: 1.1rem; font-weight: 700; color: var(--rg-ink); margin: 26px 0 8px; }
  .stApp .rg-plan { margin: 0; border-top: 1px solid var(--rg-line); }
  .stApp .rg-plan > div { display: grid; grid-template-columns: minmax(130px, 200px) 1fr; gap: 16px; padding: 10px 0; border-bottom: 1px solid var(--rg-line); }
  .stApp .rg-plan dt { font-weight: 700; color: var(--rg-ink); margin: 0; }
  .stApp .rg-plan dd { overflow-wrap: anywhere; margin: 0; color: var(--rg-ink); max-width: 68ch; }
  .stApp .rg-steps { margin: 0; padding-left: 1.4rem; color: var(--rg-ink); }
  .stApp .rg-steps li { padding: 4px 0 4px 4px; max-width: 72ch; }
  .stApp .rg-steps li::marker { font-weight: 800; color: var(--rg-blue); }
  @media (max-width: 640px) {
    .stApp .rg-plan > div { grid-template-columns: 1fr; gap: 2px; }
    .stApp .rg-level { font-size: 2.1rem; }
  }
</style>
"""

ROAD_MARK = """
<svg class="rg-mark" viewBox="0 0 44 44" aria-hidden="true">
  <rect width="44" height="44" rx="8" fill="#1B4F9C"/>
  <path d="M15 38 L19 6 H25 L29 38 Z" fill="#FFFFFF"/>
  <path d="M22 9 V14 M22 19 V25 M22 30 V36" stroke="#F2B705" stroke-width="2.4" stroke-linecap="round"/>
</svg>
"""


@st.cache_resource
def load_runtime_artifacts():
    return run_full_pipeline(PROJECT_ROOT, persist_outputs=False)


@st.cache_data
def load_input_reference_data() -> pd.DataFrame:
    columns = ["event_type", "event_cause", "corridor", "police_station", "junction", "zone", "veh_type", "latitude", "longitude"]
    candidates = [
        PROJECT_ROOT / "outputs" / "features" / "road_closure_features_v1.csv",
        PROJECT_ROOT / "outputs" / "features" / "duration_base_features_v1.csv",
        PROJECT_ROOT / "outputs" / "model_road_closure" / "model2_duration_handoff.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, usecols=lambda col: col in columns, low_memory=False)
    return pd.DataFrame(columns=columns)


def clean_options(values: pd.Series) -> list[str]:
    options = values.dropna().astype(str).str.strip()
    options = options[options.ne("") & options.str.lower().ne("nan")]
    unique_options = sorted(options.unique())
    return unique_options if unique_options else ["unknown"]


def display_option(value: str) -> str:
    return str(value).replace("_", " ").title()


def get_secret(name: str) -> str:
    try:
        value = str(st.secrets.get(name, "")).strip()
        if value:
            return value
    except Exception:
        pass
    return str(os.environ.get(name, "")).strip()


@st.cache_data(ttl=3300)
def fetch_mappls_oauth_token(client_id: str, client_secret: str) -> dict:
    data = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret}
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://outpost.mappls.com/api/security/oauth/token",
        data=data,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


PLACEHOLDER_PREFIXES = ("your_", "optional_", "paste_")


def resolve_mappls_auth() -> dict:
    """Mappls token from CLIENT_ID/CLIENT_SECRET, else MAPPLS_STATIC_KEY."""
    def real(value: str) -> str:
        return "" if value.lower().startswith(PLACEHOLDER_PREFIXES) else value

    client_id, client_secret = real(get_secret("CLIENT_ID")), real(get_secret("CLIENT_SECRET"))
    oauth_error = ""
    if client_id and client_secret:
        try:
            token_result = fetch_mappls_oauth_token(client_id, client_secret)
            access_token = str(token_result.get("access_token", "")).strip()
            if access_token:
                return {"ok": True, "access_token": access_token, "source": "CLIENT_ID / CLIENT_SECRET"}
            oauth_error = "Mappls returned no access token. Check that the Client ID and Client Secret are correct."
        except Exception as exc:
            oauth_error = f"Mappls rejected CLIENT_ID / CLIENT_SECRET ({exc}). Check that both values are copied correctly."

    static_key = real(get_secret("MAPPLS_STATIC_KEY") or get_secret("MAPPLS_ACCESS_TOKEN"))
    if static_key:
        return {"ok": True, "access_token": static_key, "source": "MAPPLS_STATIC_KEY"}

    return {
        "ok": False,
        "source": "oauth_error" if oauth_error else "missing_secret",
        "error": oauth_error or "Mappls key not found. Add MAPPLS_STATIC_KEY to .streamlit/secrets.toml (or the app's Secrets on Streamlit Cloud).",
    }


def event_input_form(history_df: pd.DataFrame, input_reference_df: pd.DataFrame | None = None) -> dict:
    input_df = input_reference_df if input_reference_df is not None and not input_reference_df.empty else history_df
    selector_df = pd.concat([input_df, history_df], ignore_index=True, sort=False)
    for col in ["corridor", "police_station", "junction", "zone"]:
        if col not in selector_df.columns:
            selector_df[col] = "unknown"

    def pick(label: str, col: str):
        return st.selectbox(label, clean_options(selector_df[col]), index=0, format_func=display_option)

    with st.form("event_input", border=True):
        st.markdown('<p class="rg-group">What happened</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            event_type = pick("Event type", "event_type")
        with b:
            event_cause = pick("Main cause", "event_cause")
        veh_type = pick("Vehicle involved", "veh_type")
        description = st.text_area(
            "Description", value="Traffic obstruction reported near major junction, congestion expected.", height=90
        )

        st.markdown('<p class="rg-group">Where</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            corridor = pick("Road corridor", "corridor")
        with b:
            junction = pick("Junction", "junction")
        a, b = st.columns(2)
        with a:
            police_station = pick("Police station", "police_station")
        with b:
            zone = pick("City zone", "zone")
        a, b = st.columns(2)
        with a:
            latitude = st.number_input("Latitude", value=float(pd.to_numeric(selector_df["latitude"], errors="coerce").median()), format="%.6f")
        with b:
            longitude = st.number_input("Longitude", value=float(pd.to_numeric(selector_df["longitude"], errors="coerce").median()), format="%.6f")

        st.markdown('<p class="rg-group">When</p>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            start_date = st.date_input("Event date", value=datetime.now().date())
        with b:
            start_clock = st.time_input("Event time", value=time(18, 0))
        with c:
            created_date = st.date_input("Reported on", value=datetime.now().date())

        submitted = st.form_submit_button("Get response plan", type="primary", width="stretch")

    return {
        "submitted": submitted,
        "event_type": event_type,
        "event_cause": event_cause,
        "start_datetime": datetime.combine(start_date, start_clock).isoformat(timespec="minutes"),
        "created_date": created_date.isoformat(),
        "latitude": float(latitude),
        "longitude": float(longitude),
        "corridor": corridor,
        "police_station": police_station,
        "junction": junction,
        "zone": zone,
        "veh_type": veh_type,
        "description": description,
    }


def priority_steps(closure_probability: float, risk_level: str, band: str, hotspot_score: float) -> list[str]:
    steps = []
    if risk_level in {"high", "critical"}:
        steps.append("Send the first response team now and update the control room when they arrive.")
    else:
        steps.append("Assign a patrol unit and reassess once the field team confirms the scene.")
    if closure_probability >= 0.50:
        steps.append("Keep one diversion route ready before traffic backs up.")
    else:
        steps.append("Watch the approach roads and prepare a diversion only if queues start building.")
    if band in {"long", "very long"}:
        steps.append("Plan for a long clearance window and alert the teams at nearby junctions.")
    else:
        steps.append("Expect a short clearance window, but keep equipment ready in case the scene escalates.")
    if hotspot_score >= 50:
        steps.append("This is a known pressure point: watch for spillover at nearby junctions.")
    return steps


def render_result(result) -> None:
    rec = result.recommendation_row.iloc[0]
    esc = lambda v: html.escape(str(v))
    closure = float(result.model1_prediction.get("road_closure_probability", 0.0))
    band = str(result.model2_prediction.get("predicted_duration_band", "unknown")).replace("_", " ").lower()
    confidence = float(result.model2_prediction.get("prediction_confidence", rec.get("prediction_confidence", 0.0)))
    confidence_note = "high" if confidence >= 0.70 else "moderate" if confidence >= 0.50 else "low"
    risk_level = str(rec["risk_level"]).lower()
    hotspot_score = float(rec.get("hotspot_score", 0.0))
    hotspot_level = str(rec.get("hotspot_level", "n/a")).replace("_", " ").capitalize()

    st.markdown(
        f"""
<section class="rg-plate" style="--rg-risk: var(--rg-{esc(risk_level)}, var(--rg-ink))" aria-label="Risk summary">
  <div class="rg-stripe" aria-hidden="true"></div>
  <div class="rg-plate-body">
    <div class="rg-verdict">
      <p class="rg-level"><span>Overall risk</span>{esc(risk_level.capitalize())}</p>
      <p class="rg-score">{float(rec['risk_score']):.0f}<small> / 100 risk score</small></p>
    </div>
    <dl class="rg-facts">
      <div><dt>Chance of road closure</dt><dd>{closure * 100:.0f}%</dd>
        <div class="rg-bar" aria-hidden="true"><i style="width:{min(closure, 1) * 100:.0f}%"></i></div></div>
      <div><dt>Expected clearance</dt><dd>{esc(band.capitalize())}<small>{esc(BAND_HOURS.get(band, ""))}</small></dd></div>
      <div><dt>Estimate reliability</dt><dd>{confidence * 100:.0f}%<small>{confidence_note}</small></dd></div>
      <div><dt>Past activity here</dt><dd>{esc(hotspot_level)}<small>pressure score {hotspot_score:.0f}</small></dd></div>
    </dl>
  </div>
</section>
""",
        unsafe_allow_html=True,
    )

    plan = [
        ("People to send", rec.get("manpower") or "2 officers and 1 patrol unit"),
        ("Barricading", rec.get("barricading") or "Local channelization with cones and signage near the incident point."),
        ("Diversion", rec.get("diversion") or "Prepare a local diversion if the queue spills to the next junction."),
        ("Control room", rec.get("control_room") or "Notify station control and check in every 15 minutes."),
        ("Equipment", str(rec.get("equipment") or "reflective jackets, traffic cones").capitalize()),
    ]
    rows = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in plan)
    steps = "".join(f"<li>{esc(s)}</li>" for s in priority_steps(closure, risk_level, band, hotspot_score))
    st.markdown(
        f'<h2 class="rg-section">Field plan</h2><dl class="rg-plan">{rows}</dl>'
        f'<h2 class="rg-section">First steps</h2><ol class="rg-steps">{steps}</ol>'
        '<h2 class="rg-section">Similar past events</h2>',
        unsafe_allow_html=True,
    )

    similar_cols = {
        "start_datetime": "When", "event_cause": "Cause", "corridor": "Corridor", "junction": "Junction",
        "police_station": "Police station", "predicted_duration_band": "Clearance", "risk_level": "Risk", "risk_score": "Score",
    }
    similar = result.similar_incidents
    cols = [c for c in similar_cols if c in similar.columns]
    table = similar[cols].head(10).rename(columns=similar_cols).copy()
    for col in ["Cause", "Corridor", "Junction", "Police station", "Clearance", "Risk"]:
        if col in table:
            table[col] = table[col].map(display_option)
    if "When" in table:
        table["When"] = pd.to_datetime(table["When"], errors="coerce", utc=True).dt.strftime("%d %b %Y, %H:%M")
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={"Score": st.column_config.NumberColumn(format="%.0f")},
    )
    st.download_button(
        "Download plan (CSV)",
        data=result.recommendation_row.to_csv(index=False).encode("utf-8"),
        file_name="roadguard_response_plan.csv",
        mime="text/csv",
    )


HOTSPOT_MAP_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;700&display=swap">
    <style>
      html, body { margin:0; padding:0; height:100%; font:13px/1.4 Overpass, system-ui, -apple-system, "Segoe UI", Arial, sans-serif; color:#1D2731; }
      #wrap { position:relative; height:__HEIGHT__px; width:100%; background:#E3E8EB; border:1px solid #CBD3D8; border-radius:6px; overflow:hidden; box-sizing:border-box; }
      #map { position:absolute; inset:0; }
      .panel { position:absolute; z-index:1000; background:#fff; border:1px solid #CBD3D8; border-radius:6px; box-shadow:0 1px 3px rgba(29,39,49,.18); padding:8px 10px; }
      .legend { left:12px; bottom:12px; }
      .legend strong { font-weight:700; }
      .gradient { width:160px; height:8px; border-radius:4px; margin:6px 0 2px; background:linear-gradient(90deg,#22c55e,#fde047,#f97316,#dc2626); }
      .legend .ends { display:flex; justify-content:space-between; color:#56636D; }
      .legend p { margin:6px 0 0; max-width:190px; color:#56636D; }
      .legend .you { display:flex; align-items:center; gap:6px; margin-top:6px; }
      .legend .you i { width:10px; height:10px; border-radius:999px; background:#1B4F9C; border:2px solid #fff; box-shadow:0 0 0 1px #1B4F9C; }
      .tools { top:12px; right:12px; display:flex; gap:6px; padding:6px; }
      .tools button { min-width:44px; height:44px; border:1px solid #CBD3D8; background:#fff; border-radius:6px; padding:0 12px; cursor:pointer; touch-action:manipulation;
                      font:700 14px Overpass, system-ui, Arial; color:#1D2731; }
      .tools button:hover { background:#EEF1F2; }
      .tools button:active { transform:translateY(1px); }
      .tools button:focus-visible { outline:2px solid #1B4F9C; outline-offset:2px; }
      .badge { top:12px; left:12px; max-width:55%; color:#8A1C16; background:#FDF0EF; border-color:#E9B8B4; }
      .live-dot { width:16px; height:16px; border-radius:999px; background:#1B4F9C; border:3px solid #fff; box-shadow:0 0 0 3px rgba(27,79,156,.45); animation:pulse 1.6s infinite; }
      @keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(27,79,156,.6); } 100% { box-shadow:0 0 0 16px rgba(27,79,156,0); } }
      @media (prefers-reduced-motion: reduce) { .live-dot { animation:none; } }
    </style>
  </head>
  <body>
    <div id="wrap">
      <div id="map" role="region" aria-label="Hotspot heatmap"></div>
      <div class="panel badge" id="engine" role="alert" style="display:none"></div>
      <div class="panel tools">
        <button id="zin" type="button" aria-label="Zoom in" title="Zoom in">+</button>
        <button id="zout" type="button" aria-label="Zoom out" title="Zoom out">&minus;</button>
        <button id="fit" type="button" title="Show all events">Fit</button>
        <button id="live" type="button" title="Go to the event you just reported">Latest event</button>
      </div>
      <div class="panel legend">
        <strong>Heat intensity</strong>
        <div class="gradient"></div>
        <div class="ends"><span>Lower</span><span>Higher</span></div>
        <p>More closures and longer clearances show brighter. Click a dark dot for details.</p>
        <div class="you" id="you"><i></i>Your latest event</div>
      </div>
    </div>
    <script>
      const points = __POINTS__;
      const center = __CENTER__;
      const token = __TOKEN__;
      const live = points.find(p => p.is_live) || null;
      const maxW = Math.max(1, ...points.map(p => p.weight));
      let api = null;
      let timer = null;

      const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
      function popup(p) { return '<b>' + esc(p.title) + '</b><br>' + esc(p.subtitle); }
      function setEngine(text) { const b = document.getElementById('engine'); b.textContent = text; b.style.display = text ? 'block' : 'none'; }
      function bounds() {
        const lats = points.map(p => p.latitude), lngs = points.map(p => p.longitude);
        return [[Math.min(...lats), Math.min(...lngs)], [Math.max(...lats), Math.max(...lngs)]];
      }

      function fail(reason) { clearTimeout(timer); setEngine('Map could not load: ' + reason + '.'); }

      function startMappls() {
        timer = setTimeout(() => { if (!api) fail('Mappls did not accept the key (check the key and the allowed domains in the Mappls console)'); }, 9000);
        window.initMap = function () {
          try {
            const map = new mappls.Map('map', { center: center, zoom: 11, zoomControl: false, scrollZoom: true, doubleClickZoom: true, geolocation: false });
            map.addListener('load', function () {
              try {
                const data = [];
                points.forEach(p => { const copies = 1 + Math.round(2 * p.weight / maxW); for (let i = 0; i < copies; i++) data.push({ lat: p.latitude, lng: p.longitude }); });
                new mappls.HeatmapLayer({ map: map, data: data, opacity: 0.85, radius: 18, fitbounds: points.length > 1,
                  gradient: ['rgba(0,0,0,0)', '#22c55e', '#fde047', '#f97316', '#dc2626'] });
                points.filter(p => !p.is_live).slice(0, 60).forEach(p => {
                  const m = new mappls.Marker({ map: map, position: { lat: p.latitude, lng: p.longitude },
                    icon: { html: '<div style="width:7px;height:7px;border-radius:999px;background:#1D2731;border:1px solid #fff;opacity:.75"></div>', width: 7, height: 7 } });
                  m.addListener('click', () => new mappls.InfoWindow({ map: map, position: { lat: p.latitude, lng: p.longitude }, content: popup(p) }));
                });
                if (live) {
                  new mappls.Marker({ map: map, position: { lat: live.latitude, lng: live.longitude },
                    icon: { html: '<div class="live-dot"></div>', width: 16, height: 16 } });
                }
                const step = d => { const z = Number(map.getZoom()) || 11; (map.setZoom ? map.setZoom(z + d) : map.zoomTo(z + d)); };
                api = {
                  zoomIn: () => step(1), zoomOut: () => step(-1),
                  fit: () => { const b = bounds(); map.fitBounds ? map.fitBounds([[b[0][1], b[0][0]], [b[1][1], b[1][0]]], { padding: 30 }) : map.setCenter(center); },
                  goLive: () => { if (!live) return; map.setCenter({ lat: live.latitude, lng: live.longitude }); map.setZoom(15); }
                };
                clearTimeout(timer);
                setEngine('');
              } catch (err) { fail('the Mappls heatmap layer failed'); }
            });
          } catch (err) { fail('the Mappls map failed to start'); }
        };
        const urls = [
          'https://sdk.mappls.com/map/sdk/web?v=3.0&layer=vector&access_token=' + token + '&callback=initMap',
          'https://apis.mappls.com/advancedmaps/api/' + token + '/map_sdk?layer=vector&v=3.0&callback=initMap'
        ];
        (function load(i) {
          const sdk = document.createElement('script');
          sdk.src = urls[i];
          sdk.onerror = () => { if (i + 1 < urls.length) { load(i + 1); } else { fail('the Mappls SDK could not be reached'); } };
          document.head.appendChild(sdk);
        })(0);
      }

      document.getElementById('zin').onclick = () => { try { api && api.zoomIn(); } catch (e) {} };
      document.getElementById('zout').onclick = () => { try { api && api.zoomOut(); } catch (e) {} };
      document.getElementById('fit').onclick = () => { try { api && api.fit(); } catch (e) {} };
      document.getElementById('live').onclick = () => { try { api && api.goLive(); } catch (e) {} };
      if (!live) { document.getElementById('live').style.display = 'none'; document.getElementById('you').style.display = 'none'; }
      startMappls();
    </script>
  </body>
</html>
"""


def show_hotspot_map(points: list[dict], center: tuple[float, float], token: str, height: int = 580) -> None:
    """Hotspot heatmap on Mappls."""
    page = (
        HOTSPOT_MAP_TEMPLATE.replace("__POINTS__", json.dumps(points))
        .replace("__CENTER__", json.dumps([float(center[0]), float(center[1])]))
        .replace("__TOKEN__", json.dumps(token))
        .replace("__HEIGHT__", str(height))
    )
    components.html(page, height=height + 4, scrolling=False)


def main() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        f'<header class="rg-head">{ROAD_MARK}<div><h1 translate="no">RoadGuard AI</h1>'
        "<p>Plan the first response to a reported traffic event in Bengaluru.</p></div></header>",
        unsafe_allow_html=True,
    )

    artifacts = load_runtime_artifacts()
    df = artifacts.risk_playbooks
    input_reference_df = load_input_reference_data()
    token_result = resolve_mappls_auth()
    access_token = token_result.get("access_token") if token_result.get("ok") else None

    tab_plan, tab_map = st.tabs(["Response plan", "Hotspot map"])

    with tab_plan:
        left, right = st.columns([5, 7], gap="large")
        with left:
            event = event_input_form(df, input_reference_df)
        if event["submitted"]:
            with st.spinner("Building the response plan…"):
                st.session_state["latest_result"] = run_live_event_workflow(PROJECT_ROOT, artifacts, event)
        with right:
            if "latest_result" in st.session_state:
                render_result(st.session_state["latest_result"])
            else:
                st.markdown(
                    '<div class="rg-empty"><strong>No event yet</strong>'
                    "Describe the event on the left and choose <b>Get response plan</b>. You will see:"
                    "<ul><li>the overall risk and chance of a road closure</li><li>how long clearance is likely to take</li>"
                    "<li>who to send, barricading and diversion</li><li>similar past events</li></ul></div>",
                    unsafe_allow_html=True,
                )

    with tab_map:
        c1, c2, c3 = st.columns([2, 3, 3])
        with c1:
            max_points = st.slider("Events to show", 100, 3500, 1500, step=100)
        with c2:
            selected_causes = st.multiselect("Causes", sorted(df["event_cause"].unique()), format_func=display_option, placeholder="All causes")
        with c3:
            selected_corridors = st.multiselect("Corridors", sorted(df["corridor"].unique()), format_func=display_option, placeholder="All corridors")

        latest_result = st.session_state.get("latest_result")
        live_event_row = latest_result.recommendation_row.iloc[0] if latest_result is not None else None
        heat_points = build_heatmap_points(
            artifacts.risk_playbooks,
            max_points=max_points,
            selected_causes=selected_causes,
            selected_corridors=selected_corridors,
            live_event_row=live_event_row,
        )
        if not access_token:
            st.error(token_result.get("error"), icon=":material/warning:")
        elif heat_points:
            center = (
                sum(point["latitude"] for point in heat_points) / len(heat_points),
                sum(point["longitude"] for point in heat_points) / len(heat_points),
            )
            show_hotspot_map(heat_points, center, access_token)
        else:
            st.info("No events match these filters. Clear a cause or corridor to see more.")


if __name__ == "__main__":
    main()
