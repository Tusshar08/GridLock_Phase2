from __future__ import annotations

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
RISK_COLORS = {"low": "#0f766e", "medium": "#ca8a04", "high": "#ea580c", "critical": "#dc2626"}

st.set_page_config(page_title="RoadGuard AI", page_icon="🚦", layout="wide")


@st.cache_resource
def load_runtime_artifacts():
    return run_full_pipeline(PROJECT_ROOT, persist_outputs=False)


@st.cache_data
def load_input_reference_data() -> pd.DataFrame:
    columns = [
        "event_type",
        "event_cause",
        "corridor",
        "police_station",
        "junction",
        "zone",
        "veh_type",
        "latitude",
        "longitude",
    ]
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
        {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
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
    st.subheader("Report a New Traffic Event")
    st.caption("Enter what is known now. The app will estimate risk and suggest the first response plan.")

    input_df = input_reference_df if input_reference_df is not None and not input_reference_df.empty else history_df
    selector_df = pd.concat([input_df, history_df], ignore_index=True, sort=False)
    for col in ["corridor", "police_station", "junction", "zone"]:
        if col not in selector_df.columns:
            selector_df[col] = "unknown"

    with st.form("event_input"):
        c1, c2, c3 = st.columns(3)
        with c1:
            event_type = st.selectbox("Event type", clean_options(selector_df["event_type"]), index=0, format_func=display_option)
            event_cause = st.selectbox("Main cause", clean_options(selector_df["event_cause"]), index=0, format_func=display_option)
            start_date = st.date_input("Event date", value=datetime.now().date())
            start_clock = st.time_input("Event time", value=time(18, 0))
        with c2:
            created_date = st.date_input("Reported date", value=datetime.now().date())
            latitude = st.number_input("Latitude", value=float(pd.to_numeric(selector_df["latitude"], errors="coerce").median()), format="%.6f")
            longitude = st.number_input("Longitude", value=float(pd.to_numeric(selector_df["longitude"], errors="coerce").median()), format="%.6f")
        with c3:
            corridor = st.selectbox("Road corridor", clean_options(selector_df["corridor"]), index=0, format_func=display_option)
            police_station = st.selectbox("Police station", clean_options(selector_df["police_station"]), index=0, format_func=display_option)
            junction = st.selectbox("Junction", clean_options(selector_df["junction"]), index=0, format_func=display_option)

        c4, c5 = st.columns(2)
        with c4:
            zone = st.selectbox("City zone", clean_options(selector_df["zone"]), index=0, format_func=display_option)
        with c5:
            veh_type = st.selectbox("Vehicle type", clean_options(selector_df["veh_type"]), index=0, format_func=display_option)

        description = st.text_area("What happened?", value="Traffic obstruction reported near major junction, congestion expected.")
        submitted = st.form_submit_button("Get Response Plan", type="primary")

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


HOTSPOT_MAP_TEMPLATE = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
      html, body { margin:0; padding:0; height:100%; font:13px/1.4 system-ui, -apple-system, Segoe UI, Arial, sans-serif; }
      #wrap { position:relative; height:__HEIGHT__px; width:100%; background:#e5e7eb; border-radius:10px; overflow:hidden; }
      #map { position:absolute; inset:0; }
      .panel { position:absolute; z-index:1000; background:#fff; border-radius:8px; box-shadow:0 1px 8px rgba(15,23,42,.25); padding:8px 10px; }
      .legend { left:12px; bottom:12px; }
      .gradient { width:160px; height:10px; border-radius:999px; margin:6px 0 2px; background:linear-gradient(90deg,#22c55e,#fde047,#f97316,#dc2626); }
      .tools { top:12px; right:12px; display:flex; gap:6px; padding:6px; }
      .tools button { border:1px solid #cbd5e1; background:#fff; border-radius:6px; padding:5px 9px; cursor:pointer; font:600 12px system-ui, Arial; color:#0f172a; }
      .tools button:hover { background:#f1f5f9; }
      .badge { top:12px; left:12px; max-width:55%; font-size:12px; color:#991b1b; background:#fef2f2; }
      .live-dot { width:16px; height:16px; border-radius:999px; background:#2563eb; border:3px solid #fff; box-shadow:0 0 0 3px rgba(37,99,235,.45); animation:pulse 1.6s infinite; }
      @keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(37,99,235,.6); } 100% { box-shadow:0 0 0 16px rgba(37,99,235,0); } }
    </style>
  </head>
  <body>
    <div id="wrap">
      <div id="map"></div>
      <div class="panel badge" id="engine" style="display:none"></div>
      <div class="panel tools">
        <button id="zin" title="Zoom in">+</button>
        <button id="zout" title="Zoom out">&minus;</button>
        <button id="fit" title="Fit all events">Fit</button>
        <button id="live" title="Go to latest event">Latest event</button>
      </div>
      <div class="panel legend">
        <strong>Heat intensity</strong>
        <div class="gradient"></div>
        <div style="display:flex;justify-content:space-between;"><span>Lower</span><span>Higher</span></div>
      </div>
    </div>
    <script>
      const points = __POINTS__;
      const center = __CENTER__;
      const token = __TOKEN__;
      const live = points.find(p => p.is_live) || null;
      const maxW = Math.max(1, ...points.map(p => p.weight));
      let api = null;      // {zoomIn, zoomOut, fit, goLive}
      let timer = null;

      function popup(p) { return '<b>' + p.title + '</b><br>' + p.subtitle; }
      function setEngine(text) { const b = document.getElementById('engine'); b.textContent = text; b.style.display = text ? 'block' : 'none'; }
      function bounds() {
        const lats = points.map(p => p.latitude), lngs = points.map(p => p.longitude);
        return [[Math.min(...lats), Math.min(...lngs)], [Math.max(...lats), Math.max(...lngs)]];
      }

      function fail(reason) { clearTimeout(timer); setEngine('Map could not load: ' + reason + '.'); }

      // Mappls native map + native HeatmapLayer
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
                    icon: { html: '<div style="width:7px;height:7px;border-radius:999px;background:#111827;border:1px solid #fff;opacity:.75"></div>', width: 7, height: 7 } });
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
      if (!live) document.getElementById('live').style.display = 'none';
      startMappls();
    </script>
  </body>
</html>
"""


def show_hotspot_map(points: list[dict], center: tuple[float, float], token: str, height: int = 560) -> None:
    """Hotspot heatmap on Mappls."""
    html = (
        HOTSPOT_MAP_TEMPLATE.replace("__POINTS__", json.dumps(points))
        .replace("__CENTER__", json.dumps([float(center[0]), float(center[1])]))
        .replace("__TOKEN__", json.dumps(token))
        .replace("__HEIGHT__", str(height))
    )
    components.html(html, height=height + 10, scrolling=False)


def main() -> None:
    st.title("RoadGuard AI")
    st.caption("Quick risk estimate, response guidance, and hotspot view for traffic events.")

    artifacts = load_runtime_artifacts()
    df = artifacts.risk_playbooks
    input_reference_df = load_input_reference_data()

    token_result = resolve_mappls_auth()
    access_token = token_result.get("access_token") if token_result.get("ok") else None

    tab_input, tab_heatmap = st.tabs(["Response Plan", "Hotspot View"])

    with tab_input:
        event = event_input_form(df, input_reference_df)
        if event["submitted"]:
            result = run_live_event_workflow(PROJECT_ROOT, artifacts, event)
            st.session_state["latest_result"] = result

        if "latest_result" in st.session_state:
            result = st.session_state["latest_result"]
            rec = result.recommendation_row.iloc[0]
            closure_probability = float(result.model1_prediction.get("road_closure_probability", 0.0))
            predicted_band = str(result.model2_prediction.get("predicted_duration_band", "unknown")).replace("_", " ").title()
            prediction_confidence = float(result.model2_prediction.get("prediction_confidence", rec.get("prediction_confidence", 0.0)))
            if prediction_confidence >= 0.70:
              confidence_note = "High"
            elif prediction_confidence >= 0.50:
              confidence_note = "Moderate"
            else:
              confidence_note = "Low"

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Overall Risk", str(rec["risk_level"]).upper())
            c2.metric("Risk Score", f"{float(rec['risk_score']):.1f}/100")
            c3.metric("Chance of Road Closure", f"{closure_probability * 100:.1f}%")
            c4.metric("Expected Clearance Time", predicted_band)

            st.subheader("Situation Snapshot")
            s1, s2, s3 = st.columns(3)
            s1.info(f"Reliability of this estimate: {prediction_confidence * 100:.1f}% ({confidence_note})")
            s2.info(f"Past activity in this area: {str(rec.get('hotspot_level', 'n/a')).replace('_', ' ').title()}")
            s3.info(f"Local pressure score: {float(rec.get('hotspot_score', 0.0)):.2f}")

            st.subheader("Recommended Field Plan")
            manpower = str(rec.get("manpower") or "2 officers + 1 patrol unit")
            barricading = str(rec.get("barricading") or "Local channelization with cones/signage near incident point.")
            diversion = str(rec.get("diversion") or "Prepare local diversion if queue spills to adjacent junction.")
            control_room = str(rec.get("control_room") or "Notify station control and monitor every 15 minutes.")
            equipment = str(rec.get("equipment") or "reflective jackets, traffic cones")

            field_plan = pd.DataFrame(
                [
                    {"Area": "People to send", "Recommendation": manpower},
                    {"Area": "Barricading", "Recommendation": barricading},
                    {"Area": "Diversion plan", "Recommendation": diversion},
                    {"Area": "Control room update", "Recommendation": control_room},
                    {"Area": "Equipment to carry", "Recommendation": equipment},
                ]
            )
            st.dataframe(field_plan, use_container_width=True, hide_index=True)

            st.subheader("Priority Actions")
            action_items = []
            if closure_probability >= 0.50:
                action_items.append("Keep one diversion route ready before traffic backs up.")
            else:
                action_items.append("Monitor the approach roads and prepare diversion only if queues start building.")
            if str(rec.get("risk_level", "")).lower() in {"high", "critical"}:
                action_items.append("Send the first response team immediately and update the control room after arrival.")
            else:
                action_items.append("Assign a patrol unit and reassess once the field team confirms the scene.")
            if predicted_band.lower() in {"long", "very long", "very_long"}:
                action_items.append("Plan for a longer clearance window and alert nearby junction teams.")
            else:
                action_items.append("Expect a shorter clearance window, but keep equipment ready in case the scene escalates.")
            if float(rec.get("hotspot_score", 0.0)) >= 50:
                action_items.append("Treat this as a known pressure point and watch spillover at nearby junctions.")
            action_cols = st.columns(len(action_items))
            for index, (column, item) in enumerate(zip(action_cols, action_items), start=1):
                with column:
                    st.info(f"Step {index}\n\n{item}")

            st.subheader("Similar Past Events")
            similar_cols = {
                "start_datetime": "When",
                "event_cause": "Cause",
                "corridor": "Corridor",
                "police_station": "Police Station",
                "junction": "Junction",
                "zone": "Zone",
                "predicted_duration_band": "Clearance Time",
                "risk_level": "Risk",
                "risk_score": "Score",
            }
            cols = [c for c in similar_cols if c in result.similar_incidents.columns]
            st.dataframe(
                result.similar_incidents[cols].head(10).rename(columns=similar_cols),
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Response Details",
                data=result.recommendation_row.to_csv(index=False).encode("utf-8"),
                file_name="roadguard_ai_response_details.csv",
                mime="text/csv",
            )
        else:
            st.info("Fill the event details and click Get Response Plan.")

    with tab_heatmap:
        st.subheader("City Hotspots")
        st.caption("Use this view to see where events may need extra attention. Your latest reported event is highlighted when available.")
        c1, c2, c3 = st.columns(3)
        with c1:
            max_points = st.slider("Events to show", 100, 3500, 1500, step=100)
        with c2:
            selected_causes = st.multiselect("Show only these causes", sorted(df["event_cause"].unique()), format_func=display_option)
        with c3:
            selected_corridors = st.multiselect("Show only these corridors", sorted(df["corridor"].unique()), format_func=display_option)

        live_event_row = None
        latest_result = st.session_state.get("latest_result")
        if latest_result is not None:
            live_event_row = latest_result.recommendation_row.iloc[0]

        heat_points = build_heatmap_points(
            artifacts.risk_playbooks,
            max_points=max_points,
            selected_causes=selected_causes,
            selected_corridors=selected_corridors,
            live_event_row=live_event_row,
        )
        if not access_token:
            st.error(token_result.get("error"), icon="⚠️")
        elif heat_points:
            center = (
                sum(point["latitude"] for point in heat_points) / len(heat_points),
                sum(point["longitude"] for point in heat_points) / len(heat_points),
            )
            show_hotspot_map(heat_points, center, access_token)
        else:
            st.info("No heatmap points match the current filters.")

if __name__ == "__main__":
    main()
