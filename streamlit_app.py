"""
Solar PV Performance Monitor
-----------------------------
TAB 1 - Historical Performance:
  Compares ACTUAL daily generation against a WEATHER-CORRECTED EXPECTED
  baseline (Performance Ratio, IEC 61724) to catch silent underperformance
  (dust, shading, faults) over days/weeks.

TAB 2 - Live Monitor:
  Reads `dashboard_combined.csv` -- the file exported by the MATLAB
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go

st.set_page_config(page_title="Solar PV Performance Monitor", layout="wide")
st.title("Solar PV Performance Monitor")
st.caption(
    "Live protection-layer status (from Simulink) + historical "
    "weather-adjusted performance tracking, in one dashboard."
)

# Weather corected performance ratio

def render_historical_tab():
    st.sidebar.header("System Details")

    capacity_kw = st.sidebar.number_input(
        "Installed capacity (kW)", min_value=0.5, value=3.0, step=0.5
    )
    latitude = st.sidebar.number_input("Latitude", value=19.0760, format="%.4f")
    longitude = st.sidebar.number_input("Longitude", value=72.8777, format="%.4f")
    tariff = st.sidebar.number_input(
        "Electricity tariff (Rs/kWh)", value=8.0, step=0.5
    )
    derate = st.sidebar.slider(
        "System derate factor (inverter/wiring losses)",
        min_value=0.60, max_value=0.90, value=0.78, step=0.01,
        help="Fraction of theoretical sun energy actually converted to usable "
             "AC power, even when the system is perfectly healthy."
    )
    pr_alert_threshold = st.sidebar.slider(
        "Alert threshold (Performance Ratio)",
        min_value=0.40, max_value=0.80, value=0.65, step=0.05,
        help="Days with PR below this value are flagged as anomalies."
    )

    st.sidebar.header("Generation Data")
    data_mode = st.sidebar.radio(
        "Data source", ["Upload my own CSV", "Use sample data (for demo)"]
    )

    @st.cache_data
    def generate_sample_data(scenario: str, capacity_kw: float, derate: float,
                              days: int = 30, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.date_range(
            end=pd.Timestamp.today().normalize() - pd.Timedelta(days=7),
            periods=days,
        )
        base = capacity_kw * 4.5 * derate
        noise = rng.normal(0, base * 0.05, size=days)
        actual = np.full(days, base) + noise

        if scenario == "dusty":
            decline = np.linspace(0, 0.30, days)
            actual = actual * (1 - decline)
        elif scenario == "faulty":
            fault_day = days // 2
            actual[fault_day:] *= 0.55

        actual = np.clip(actual, 0, None)
        return pd.DataFrame({"date": dates, "actual_kwh": actual})

    if data_mode == "Upload my own CSV":
        uploaded_file = st.sidebar.file_uploader(
            "CSV with columns: date, actual_kwh", type="csv", key="hist_upload"
        )
        if uploaded_file is None:
            st.info("Upload a CSV to continue, or switch to sample data in the sidebar.")
            return
        gen_df = pd.read_csv(uploaded_file)
        missing_cols = {"date", "actual_kwh"} - set(gen_df.columns)
        if missing_cols:
            st.error(
                f"Uploaded CSV is missing required column(s): {missing_cols}. "
                f"Expected exactly: date, actual_kwh"
            )
            return
        gen_df["date"] = pd.to_datetime(gen_df["date"])
    else:
        scenario = st.sidebar.selectbox(
            "Sample scenario", ["healthy", "dusty", "faulty"]
        )
        gen_df = generate_sample_data(scenario, capacity_kw, derate)

    gen_df = gen_df.sort_values("date").reset_index(drop=True)
    gen_df["date"] = pd.to_datetime(gen_df["date"]).dt.normalize()

    @st.cache_data(show_spinner="Fetching historical weather data...")
    def fetch_irradiance(lat, lon, start_date, end_date):
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "shortwave_radiation_sum",
            "timezone": "auto",
        }
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()["daily"]
        df = pd.DataFrame(
            {"date": pd.to_datetime(data["time"]), "ghi_mj": data["shortwave_radiation_sum"]}
        )
        df["ghi_kwh_m2"] = df["ghi_mj"] / 3.6
        return df

    start_date = gen_df["date"].min().strftime("%Y-%m-%d")
    end_date = gen_df["date"].max().strftime("%Y-%m-%d")

    try:
        weather_df = fetch_irradiance(latitude, longitude, start_date, end_date)
        merged = gen_df.merge(weather_df, on="date", how="left")
    except Exception as e:
        st.error(
            f"Could not fetch weather data: {e}\n\n"
            f"If this happens during your live demo, switch to 'Use sample "
            f"data' in the sidebar as a fallback."
        )
        return

    missing_weather = merged["ghi_kwh_m2"].isna().sum()
    if missing_weather == len(merged):
        st.error(
            "No weather data could be matched to your generation dates. "
            "This usually means the date range is too recent (the weather "
            "archive has a short reporting lag) — try a range ending a week "
            "or more in the past."
        )
        return
    elif missing_weather > 0:
        st.warning(
            f"{missing_weather} day(s) had no matching weather data and will "
            f"be excluded from the analysis."
        )
        merged = merged.dropna(subset=["ghi_kwh_m2"]).reset_index(drop=True)

    merged["expected_kwh"] = merged["ghi_kwh_m2"] * capacity_kw * derate
    safe_expected = merged["expected_kwh"].replace(0, np.nan)
    merged["performance_ratio"] = merged["actual_kwh"] / safe_expected
    merged["loss_kwh"] = (merged["expected_kwh"] - merged["actual_kwh"]).clip(lower=0)
    merged["loss_rupees"] = merged["loss_kwh"] * tariff

    def classify_anomaly(df, threshold):
        df = df.copy()
        df["flag"] = "Normal"
        below = df["performance_ratio"] < threshold

        pr_change = df["performance_ratio"].diff()
        sudden = below & (pr_change < -0.15)
        df.loc[sudden, "flag"] = "Sudden Drop"

        rolling_slope = df["performance_ratio"].rolling(7).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 7 else np.nan
        )
        gradual = below & (rolling_slope < -0.01) & (df["flag"] == "Normal")
        df.loc[gradual, "flag"] = "Gradual Decline"

        df.loc[below & (df["flag"] == "Normal"), "flag"] = "Underperforming"
        return df

    merged = classify_anomaly(merged, pr_alert_threshold)

    col1, col2, col3 = st.columns(3)
    avg_pr = merged["performance_ratio"].mean()
    col1.metric("Average Performance Ratio", f"{avg_pr:.2f}" if pd.notna(avg_pr) else "N/A")
    col2.metric("Total Energy Lost", f"{merged['loss_kwh'].sum():.1f} kWh")
    col3.metric("Estimated Loss", f"Rs {merged['loss_rupees'].sum():,.0f}")

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=merged["date"], y=merged["expected_kwh"],
        name="Expected (weather-adjusted)", line=dict(color="gray", dash="dash")
    ))
    fig1.add_trace(go.Scatter(
        x=merged["date"], y=merged["actual_kwh"],
        name="Actual", line=dict(color="green")
    ))
    fig1.update_layout(
        title="Actual vs Expected Generation", yaxis_title="kWh/day", height=400
    )
    st.plotly_chart(fig1, use_container_width=True)

    colors = merged["flag"].map({
        "Normal": "green", "Sudden Drop": "red",
        "Gradual Decline": "orange", "Underperforming": "gold"
    })
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=merged["date"], y=merged["performance_ratio"],
        mode="lines+markers", marker=dict(color=colors, size=8),
        line=dict(color="lightgray"), name="Performance Ratio"
    ))
    fig2.add_hline(y=pr_alert_threshold, line_dash="dot", line_color="red",
                    annotation_text="Alert threshold")
    fig2.update_layout(title="Performance Ratio Over Time", yaxis_title="PR", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    anomalies = merged[merged["flag"] != "Normal"]
    if len(anomalies) > 0:
        st.subheader("Flagged Days")
        recommendation = {
            "Sudden Drop": "Possible wiring/connection fault — recommend inspection.",
            "Gradual Decline": "Likely dust/soiling buildup — consider cleaning panels.",
            "Underperforming": "Output below expected — monitor for a developing pattern.",
        }
        anomalies = anomalies.copy()
        anomalies["Likely Cause / Action"] = anomalies["flag"].map(recommendation)
        st.dataframe(
            anomalies[["date", "actual_kwh", "expected_kwh", "performance_ratio",
                       "flag", "Likely Cause / Action"]],
            use_container_width=True,
        )
    else:
        st.success("No anomalies detected — system performing within expected range.")



# LIVE MONITOR 

def render_live_monitor_tab():
    st.subheader("Live Monitor — Protection Layer (Simulink Export)")
    st.caption(
        "Reads dashboard_combined.csv — the file your MATLAB/Simulink model "
        "exports after Stateflow decides each substring's state and MATLAB "
        "picks the worst-case status per timestep. This tab only displays "
        "what Simulink already decided; no control logic runs here."
    )
    st.markdown(
        "**Expected columns:** `Time, Irradiance (W/m²), Panel Temp (°C), "
        "Piezo Reading (mV), MOSFET Status, System Status`"
    )

    live_file = st.file_uploader(
        "Upload dashboard_combined.csv", type="csv", key="live_upload"
    )

    if live_file is None:
        st.info("Upload dashboard_combined.csv from your Simulink export to view it here.")
        return

    live_df = pd.read_csv(live_file)

    required_cols = {"Time", "Irradiance (W/m²)", "Panel Temp (°C)",
                      "Piezo Reading (mV)", "MOSFET Status", "System Status"}
    missing_cols = required_cols - set(live_df.columns)
    if missing_cols:
        st.error(f"CSV is missing required column(s): {missing_cols}")
        return

    live_df["row"] = range(len(live_df))

    status_counts = live_df["System Status"].value_counts()
    n_normal = status_counts.get("🟢 NORMAL", 0)
    n_warning = status_counts.get("🟠 WARNING", 0)
    n_fault = status_counts.get("🔴 FAULT", 0)

    scol1, scol2, scol3 = st.columns(3)
    scol1.metric("Normal samples", int(n_normal))
    scol2.metric("Warning samples", int(n_warning))
    scol3.metric("Fault samples", int(n_fault))

    is_abnormal = (live_df["System Status"] != "🟢 NORMAL").astype(int)
    n_events = (is_abnormal.diff().fillna(0) == 1).sum()
    if len(live_df) > 0 and n_events > max(3, len(live_df) * 0.15):
        st.warning(
            f"Detected {n_events} separate warning/fault events across "
            f"{len(live_df)} samples — this looks like frequent flickering "
            f"rather than a few sustained events. If your Stateflow chart "
            f"doesn't yet require the state to persist for several seconds "
            f"before triggering, brief transient events (e.g. a passing "
            f"bird's shadow) may be getting flagged the same as real faults."
        )

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=live_df["row"], y=live_df["Panel Temp (°C)"],
        name="Panel Temp (°C)", line=dict(color="orangered"),
    ))
    fig3.update_layout(
        title="Panel Temperature Over Time", xaxis_title="Sample", yaxis_title="°C", height=350,
    )
    st.plotly_chart(fig3, use_container_width=True)

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=live_df["row"], y=live_df["Piezo Reading (mV)"],
        name="Piezo Reading (mV)", line=dict(color="dodgerblue"),
    ))
    fig4.update_layout(
        title="Piezo Sensor Reading Over Time", xaxis_title="Sample", yaxis_title="mV", height=350,
    )
    st.plotly_chart(fig4, use_container_width=True)

    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=live_df["row"], y=live_df["Irradiance (W/m²)"],
        name="Irradiance (W/m²)", line=dict(color="gold"),
    ))
    fig5.update_layout(
        title="Irradiance Over Time", xaxis_title="Sample", yaxis_title="W/m²", height=350,
    )
    st.plotly_chart(fig5, use_container_width=True)

    events = live_df[live_df["System Status"] != "🟢 NORMAL"].copy()
    if len(events) > 0:
        st.subheader("Protection Events")
        events["group"] = (events["System Status"] != events["System Status"].shift()).cumsum()
        summary = events.groupby("group").agg(
            status=("System Status", "first"),
            mosfet=("MOSFET Status", "first"),
            start_time=("Time", "first"),
            end_time=("Time", "last"),
            samples=("row", "count"),
        ).reset_index(drop=True)
        st.dataframe(summary, use_container_width=True)
    else:
        st.success("No warning/fault events in this log — system operated normally throughout.")


#TABS

tab1, tab2 = st.tabs(["Historical Performance", "Live Monitor"])

with tab1:
    render_historical_tab()

with tab2:
    render_live_monitor_tab()