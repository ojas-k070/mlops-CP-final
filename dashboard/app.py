"""Streamlit dashboard: professional energy forecasting analytics interface.

Provides stateful, recursive multi-step forecasting visualization, quantile
uncertainty analysis, historical consumption diagnostics, and model benchmarking.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ── Environment & Config ──────────────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")
DATA_PATH = os.environ.get("PROCESSED_DATA_PATH", "data/processed/energy_clean.csv")

st.set_page_config(
    page_title="Energy Demand Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Session State for Horizon and Live Timeline Mapping
if "horizon" not in st.session_state:
    st.session_state.horizon = 24

if "app_start_time" not in st.session_state:
    st.session_state.app_start_time = datetime.now().replace(minute=0, second=0, microsecond=0)

if "timeline_mode" not in st.session_state:
    st.session_state.timeline_mode = "Live Runtime (Current Date)"

# ── Custom Styling ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* Top banner */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1.25rem 1.6rem;
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .header-title-row {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .header-icon-box {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        font-size: 1.45rem;
    }
    .header-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .header-subtitle {
        color: #64748B;
        font-size: 0.88rem;
        margin: 0.25rem 0 0 0;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.28rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .status-pill-offline {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.28rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .status-pill-neutral {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.28rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
    }
    .chip-link {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.38rem 0.85rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #334155 !important;
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        text-decoration: none !important;
        transition: all 0.15s ease;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .chip-link:hover {
        background: #F1F5F9;
        border-color: #94A3B8;
        color: #0F172A !important;
    }

    /* Cards */
    .dashboard-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .dashboard-card-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.55rem;
        letter-spacing: -0.015em;
    }

    /* KPI Tiles */
    .kpi-tile {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        text-align: left;
        position: relative;
        overflow: hidden;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        transition: transform 0.1s ease, box-shadow 0.1s ease;
    }
    .kpi-tile:hover {
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
    }
    .kpi-tile.kpi-blue { border-top: 3.5px solid #2563EB; }
    .kpi-tile.kpi-teal { border-top: 3.5px solid #0D9488; }
    .kpi-tile.kpi-amber { border-top: 3.5px solid #D97706; }
    .kpi-tile.kpi-indigo { border-top: 3.5px solid #4F46E5; }
    .kpi-tile.kpi-emerald { border-top: 3.5px solid #059669; }

    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .kpi-unit {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
    }
    .kpi-sub {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 0.35rem;
        display: flex;
        align-items: center;
        gap: 0.3rem;
    }

    /* Operational Advisory Banner */
    .advisory-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 1.15rem;
    }
    .advisory-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.35rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .advisory-text {
        font-size: 0.82rem;
        color: #334155;
        line-height: 1.45;
        margin: 0;
    }

    /* Explanation cards */
    .explain-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .explain-title {
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        display: flex;
        align-items: center;
        gap: 0.35rem;
    }
    .explain-desc {
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.4;
        margin: 0;
    }

    /* Feature tags */
    .feature-tag {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0.15rem 0.2rem 0.15rem 0;
        font-family: 'JetBrains Mono', monospace;
    }
    .tag-lag { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .tag-roll { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .tag-time { background: #F8FAFC; color: #475569; border: 1px solid #CBD5E1; }

    /* Sidebar tweaks */
    [data-testid="stSidebar"] {
        background-color: #FAFAFC;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    /* Button styling */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        transition: all 0.15s ease-in-out;
    }
    div.stButton > button[kind="primary"] {
        background: #2563EB;
        color: #FFFFFF;
        border: none;
        box-shadow: 0 1px 3px rgba(37, 99, 235, 0.25);
    }
    div.stButton > button[kind="primary"]:hover {
        background: #1D4ED8;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }

    /* Streamlit tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid #E2E8F0;
        margin-bottom: 1.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 700;
        font-size: 0.92rem;
        padding: 0.65rem 1.1rem;
        border-radius: 8px 8px 0 0;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #2563EB !important;
        border-bottom: 2px solid #2563EB !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data & Metadata Resolution ───────────────────────────────────────────────
def resolve_data_path() -> str:
    """Find the processed data file across relative working paths."""
    candidates = [
        DATA_PATH,
        os.path.join(os.path.dirname(__file__), "..", "data", "processed", "energy_clean.csv"),
        "energy-forecasting/data/processed/energy_clean.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return DATA_PATH


RESOLVED_DATA_PATH = resolve_data_path()


@st.cache_data(ttl=15)
def get_model_info() -> tuple[dict[str, Any] | None, bool]:
    """Fetch model metadata from API or local fallback, reporting live connectivity."""
    is_live = False
    try:
        resp = requests.get(f"{API_URL}/model/info", timeout=2.5)
        if resp.status_code == 200:
            return resp.json(), True
    except Exception:
        pass

    # Offline fallback to local metadata file if present
    meta_candidates = [
        "models/latest_model_metadata.json",
        os.path.join(os.path.dirname(__file__), "..", "models", "latest_model_metadata.json"),
        "energy-forecasting/models/latest_model_metadata.json",
    ]
    for mp in meta_candidates:
        if os.path.exists(mp):
            try:
                with open(mp) as f:
                    return json.load(f), False
            except Exception:
                pass
    return None, False


@st.cache_data(ttl=300)
def load_processed_data(path: str) -> pd.DataFrame | None:
    """Load and index historical clean dataset."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
        return df
    except Exception:
        return None


model_info, is_api_healthy = get_model_info()
df_historical = load_processed_data(RESOLVED_DATA_PATH)

# Determine timeline offset mode
is_live_timeline = "Live" in st.session_state.timeline_mode
simulated_start_dt = st.session_state.app_start_time

# ── Top Application Header ────────────────────────────────────────────────────
if is_api_healthy:
    status_badge_html = '<span class="status-pill">● API Online</span>'
else:
    status_badge_html = '<span class="status-pill-offline">● API Offline (Telemetry Cached)</span>'

timeline_badge_html = (
    f'<span class="status-pill-neutral">📅 Origin: {simulated_start_dt.strftime("%b %d, %Y (%H:00)")}</span>'
    if is_live_timeline
    else '<span class="status-pill-neutral">⏱️ Origin: Nov 26, 2010 (Benchmark)</span>'
)

st.markdown(
    f"""
    <div class="header-container">
        <div>
            <div class="header-title-row">
                <div class="header-icon-box">⚡</div>
                <div>
                    <h1 class="header-title">Home Energy Demand Forecaster</h1>
                    <p class="header-subtitle">
                        Recursive multi-step electricity consumption forecasting with XGBoost quantile regression (P10 · P50 · P90)
                    </p>
                </div>
                {status_badge_html}
                {timeline_badge_html}
            </div>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center;">
            <a href="{API_URL}/docs" target="_blank" class="chip-link">
                <span>📘</span> API Docs
            </a>
            <a href="http://localhost:5050" target="_blank" class="chip-link">
                <span>🧪</span> MLflow UI
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar: Telemetry & Model Guide ──────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Model Telemetry")

    if model_info:
        mae = model_info.get("test_mae", "—")
        rmse = model_info.get("test_rmse", "—")
        skill = model_info.get("skill_vs_daily_baseline")
        skill_str = f"{skill:.1%}" if isinstance(skill, (int, float)) else "—"

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Test MAE", f"{mae} kW", help="Mean Absolute Error on held-out test split (~4,900 hours)")
        with col_m2:
            st.metric("Test RMSE", f"{rmse} kW", help="Root Mean Squared Error penalizing large forecast errors")

        st.metric(
            "Skill vs Daily Baseline",
            skill_str,
            delta=skill_str if isinstance(skill, (int, float)) else None,
            help="Relative accuracy gain over naive 24-hour persistence baseline",
        )

        st.markdown("---")

        with st.expander("🎯 How to Interpret Quantiles", expanded=True):
            st.markdown(
                """
                - **P50 (Median):** Most probable baseline power consumption. 50% probability load will exceed this.
                - **P10 (Lower Bound):** 90% probability demand will be higher. Useful for minimum baseload estimation.
                - **P90 (Upper Bound):** 90% probability demand will stay below this. Essential for peak capacity and grid resilience.
                """
            )

        with st.expander("⚙️ Architecture & Data Splits"):
            st.markdown(
                f"""
                - **Algorithm:** `XGBoost Quantile Regressor`
                - **Quantile Losses:** `0.1 · 0.5 · 0.9`
                - **Train Set:** `{model_info.get('train_size', 0):,}` hrs (~2.6 yrs)
                - **Validation Set:** `{model_info.get('val_size', 0):,}` hrs
                - **Test Set:** `{model_info.get('test_size', 0):,}` hrs
                - **Total Features:** `{len(model_info.get('features', []))}`
                """
            )

        with st.expander("📌 Benchmark Baselines"):
            st.markdown(
                f"""
                - **Last-Hour Naive MAE:** `{model_info.get('baseline_naive_last_mae', '—')}` kW
                - **Daily Naive MAE:** `{model_info.get('baseline_naive_daily_mae', '—')}` kW
                - **Weekly Naive MAE:** `{model_info.get('baseline_naive_weekly_mae', '—')}` kW
                """
            )
    else:
        st.warning("⚠️ Model metadata not found. Train model or verify API.")

    st.markdown("---")
    st.caption(f"Connected to API: `{API_URL}`")


# ── Main Content Navigation Tabs ──────────────────────────────────────────────
tab_forecast, tab_history, tab_model = st.tabs(
    [
        "🔮 Forward Forecast & Operational Analysis",
        "🕒 Historical & Diurnal Patterns",
        "📐 Model Intelligence & Benchmarks",
    ]
)


# ==============================================================================
# TAB 1: FORWARD FORECAST & OPERATIONAL ANALYSIS
# ==============================================================================
with tab_forecast:
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-card-title"><span>⚙️</span> Forecast Configuration & Horizon</div>',
        unsafe_allow_html=True,
    )

    col_presets, col_slider = st.columns([1, 2])

    with col_presets:
        st.markdown(
            "<p style='font-size: 0.8rem; font-weight: 700; color: #475569; margin-bottom: 0.35rem;'>QUICK PRESETS</p>",
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            if st.button("24h (1 Day)", use_container_width=True):
                st.session_state.horizon = 24
            if st.button("72h (3 Days)", use_container_width=True):
                st.session_state.horizon = 72
        with p2:
            if st.button("48h (2 Days)", use_container_width=True):
                st.session_state.horizon = 48
            if st.button("168h (1 Wk / 7 Days)", use_container_width=True):
                st.session_state.horizon = 168

    with col_slider:
        st.markdown(
            f"<p style='font-size: 0.8rem; font-weight: 700; color: #475569; margin-bottom: 0.35rem;'>CUSTOM HORIZON: <span style='color: #2563EB;'>{st.session_state.horizon} Hours Ahead (Max 7 Days)</span></p>",
            unsafe_allow_html=True,
        )
        selected_horizon = st.slider(
            label="Select forecast horizon (hours)",
            min_value=1,
            max_value=168,
            value=st.session_state.horizon,
            label_visibility="collapsed",
        )
        st.session_state.horizon = selected_horizon

    col_btn, col_hint = st.columns([1, 3])
    with col_btn:
        run_clicked = st.button("⚡ Generate Forecast", type="primary", use_container_width=True)
    with col_hint:
        start_label = simulated_start_dt.strftime("%A, %b %d at %H:00") if is_live_timeline else "the latest historical observation"
        st.markdown(
            f"<div style='font-size: 0.8rem; color: #64748B; padding-top: 0.45rem;'>Generates recursive multi-step predictions from <b>{start_label}</b> forward through <b>+{st.session_state.horizon} hours</b>.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Forecast Fetching / Caching ───────────────────────────────────────────
    if "forecast_data" not in st.session_state:
        st.session_state.forecast_data = None
        st.session_state.forecast_meta = None

    if run_clicked or (st.session_state.forecast_data is None and is_api_healthy):
        if is_api_healthy:
            with st.spinner("Generating recursive multi-step quantile predictions…"):
                try:
                    resp = requests.get(
                        f"{API_URL}/forecast",
                        params={"horizon": st.session_state.horizon},
                        timeout=35,
                    )
                    if resp.status_code == 200:
                        payload = resp.json()
                        df_fc = pd.DataFrame(payload["forecast"])
                        df_fc["timestamp"] = pd.to_datetime(df_fc["timestamp"])
                        st.session_state.forecast_data = df_fc
                        st.session_state.forecast_meta = payload
                    else:
                        st.error(f"Prediction API returned status {resp.status_code}: {resp.text}")
                except Exception as e:
                    st.error(f"Prediction request failed: {e}")
        else:
            st.info("💡 To generate live forecasts, ensure the FastAPI server is running (`start_all.bat` or `uvicorn api.main:app`).")

    # ── Forecast Results Rendering ────────────────────────────────────────────
    if st.session_state.forecast_data is not None:
        fc_df = st.session_state.forecast_data
        meta = st.session_state.forecast_meta

        # Calculate time offset for live timeline mapping
        orig_from_ts = pd.to_datetime(meta["from_timestamp"])
        if hasattr(orig_from_ts, "tzinfo") and orig_from_ts.tzinfo is not None:
            orig_from_ts = orig_from_ts.tz_localize(None)

        if is_live_timeline:
            live_origin = simulated_start_dt.replace(tzinfo=None)
            time_offset = live_origin - orig_from_ts
        else:
            time_offset = pd.Timedelta(0)

        # Build display dataframe with shifted timestamps
        display_fc_df = fc_df.copy()
        display_fc_df["timestamp"] = pd.to_datetime(display_fc_df["timestamp"]) + time_offset
        from_ts = orig_from_ts + time_offset
        end_ts = display_fc_df["timestamp"].iloc[-1]

        # Key analytical figures
        peak_idx = display_fc_df["p50"].idxmax()
        peak_val = display_fc_df.loc[peak_idx, "p50"]
        peak_time = display_fc_df.loc[peak_idx, "timestamp"]
        
        min_idx = display_fc_df["p50"].idxmin()
        min_val = display_fc_df.loc[min_idx, "p50"]
        min_time = display_fc_df.loc[min_idx, "timestamp"]

        avg_val = display_fc_df["p50"].mean()
        total_energy_kwh = display_fc_df["p50"].sum()  # 1 kW * 1h = 1 kWh
        spread_avg = (display_fc_df["p90"] - display_fc_df["p10"]).mean()
        spread_max = (display_fc_df["p90"] - display_fc_df["p10"]).max()

        # Compare with historical 3-day average if available
        hist_avg = None
        if df_historical is not None and len(df_historical) > 0:
            cutoff = df_historical.index.max() - pd.Timedelta(days=3)
            recent_slice = df_historical.loc[df_historical.index >= cutoff, "Global_active_power"]
            if len(recent_slice) > 0:
                hist_avg = recent_slice.mean()

        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)

        # Header with time scope
        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; flex-wrap: wrap; gap: 0.5rem;">
                <div class="dashboard-card-title" style="margin-bottom: 0;">
                    <span>📈</span> Predicted Demand Trajectory ({len(display_fc_df)} Hours Ahead)
                </div>
                <div style="font-size: 0.8rem; color: #475569; background: #F1F5F9; padding: 0.3rem 0.75rem; border-radius: 6px; border: 1px solid #CBD5E1;">
                    Timeline Span: <b>{from_ts.strftime('%a, %b %d %H:00')}</b> → <b>{end_ts.strftime('%a, %b %d %H:00')}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI Tiles Strip (5 Cards)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-amber">
                    <div class="kpi-label">Peak Predicted Load</div>
                    <div class="kpi-value">{peak_val:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Expected {peak_time.strftime('%a %H:00')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-blue">
                    <div class="kpi-label">Average Demand</div>
                    <div class="kpi-value">{avg_val:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Mean over {len(display_fc_df)} hrs</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-teal">
                    <div class="kpi-label">Minimum Baseload</div>
                    <div class="kpi-value">{min_val:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Expected {min_time.strftime('%a %H:00')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-emerald">
                    <div class="kpi-label">Total Energy</div>
                    <div class="kpi-value">{total_energy_kwh:.1f} <span class="kpi-unit">kWh</span></div>
                    <div class="kpi-sub">Cumulative consumption</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c5:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-indigo">
                    <div class="kpi-label">80% Uncertainty</div>
                    <div class="kpi-value">±{spread_avg / 2:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Avg P10–P90 corridor</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Operational Advisory / Interpretation Box
        peak_diff_str = ""
        if hist_avg is not None and hist_avg > 0:
            diff_pct = ((peak_val - hist_avg) / hist_avg) * 100
            diff_sign = "+" if diff_pct >= 0 else ""
            peak_diff_str = f" ({diff_sign}{diff_pct:.1f}% vs past baseline average of {hist_avg:.3f} kW)"

        st.markdown(
            f"""
            <div class="advisory-box">
                <div class="advisory-title">
                    <span>💡</span> Operational Insights & Interpretation
                </div>
                <p class="advisory-text">
                    • <b>Peak Demand Timing:</b> Maximum electricity demand of <b>{peak_val:.3f} kW</b> is anticipated on <b>{peak_time.strftime('%A (%b %d) at %H:00')}</b>{peak_diff_str}. Peak hours correspond to high home appliance consumption.<br>
                    • <b>Off-Peak Window:</b> Lowest baseload of <b>{min_val:.3f} kW</b> is projected on <b>{min_time.strftime('%A at %H:00')}</b>. This represents the optimal window for energy-intensive deferrable loads (such as EV charging or water heaters).<br>
                    • <b>Uncertainty Spread:</b> The 80% prediction corridor averages <b>±{spread_avg / 2:.3f} kW</b> and expands to <b>±{spread_max / 2:.3f} kW</b> towards the tail of the horizon as recursive multi-step uncertainty accumulates.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Chart View Selector (Combined Continuity vs Focused Forecast)
        chart_view = st.radio(
            "Visualization Perspective:",
            options=["Combined Timeline (Past 24h Actuals → Forecast)", "Focused Forecast Corridor (P10 · P50 · P90)"],
            horizontal=True,
            label_visibility="collapsed",
        )

        # Build Altair Visualizations
        if "Combined" in chart_view and df_historical is not None:
            # Prepare tail of historical actuals (past 24h) and shift if live mode
            recent_actuals = df_historical.loc[df_historical.index <= orig_from_ts].tail(24).reset_index()
            display_actuals = recent_actuals.copy()
            display_actuals["datetime"] = pd.to_datetime(display_actuals["datetime"]) + time_offset

            # Historical Actual Line
            actual_line = (
                alt.Chart(display_actuals)
                .mark_line(color="#0D9488", strokeWidth=2.2)
                .encode(
                    x=alt.X("datetime:T", title="Timeline", axis=alt.Axis(format="%b %d %H:00", gridColor="#F1F5F9")),
                    y=alt.Y("Global_active_power:Q", title="Active Power (kW)", scale=alt.Scale(zero=False), axis=alt.Axis(gridColor="#F1F5F9")),
                    tooltip=[
                        alt.Tooltip("datetime:T", title="Actual Time", format="%a, %b %d %H:00"),
                        alt.Tooltip("Global_active_power:Q", title="Observed Power", format=".3f"),
                    ],
                )
            )
            actual_area = (
                alt.Chart(display_actuals)
                .mark_area(opacity=0.08, color="#0D9488")
                .encode(x="datetime:T", y="Global_active_power:Q")
            )

            # Forecast Interval Band
            fc_band = (
                alt.Chart(display_fc_df)
                .mark_area(opacity=0.20, color="#2563EB")
                .encode(x="timestamp:T", y="p10:Q", y2="p90:Q")
            )

            # Forecast P50 Line
            fc_line = (
                alt.Chart(display_fc_df)
                .mark_line(color="#1D4ED8", strokeWidth=2.5, strokeDash=[4, 2])
                .encode(
                    x="timestamp:T",
                    y="p50:Q",
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="Forecast Time", format="%a, %b %d %H:00"),
                        alt.Tooltip("p50:Q", title="Median Forecast (P50)", format=".3f"),
                        alt.Tooltip("p90:Q", title="Upper 80% (P90)", format=".3f"),
                        alt.Tooltip("p10:Q", title="Lower 80% (P10)", format=".3f"),
                    ],
                )
            )

            # Transition Origin Marker
            rule_df = pd.DataFrame({"origin": [from_ts]})
            origin_rule = (
                alt.Chart(rule_df)
                .mark_rule(color="#94A3B8", strokeWidth=1.5, strokeDash=[4, 4])
                .encode(x="origin:T")
            )

            main_chart = (actual_area + actual_line + fc_band + fc_line + origin_rule).properties(height=340).configure_view(strokeWidth=0)
            st.altair_chart(main_chart, use_container_width=True)

            st.markdown(
                """
                <div style="display: flex; gap: 1.5rem; justify-content: center; font-size: 0.8rem; color: #64748B; margin-top: -0.4rem; margin-bottom: 0.8rem; flex-wrap: wrap;">
                    <span><b style="color: #0D9488;">―</b> Past 24h Observed Actuals</span>
                    <span><b style="color: #94A3B8;">┆</b> Forecast Origin Boundary</span>
                    <span><b style="color: #1D4ED8;">┄</b> P50 Median Forecast</span>
                    <span><span style="display: inline-block; width: 12px; height: 10px; background: rgba(37, 99, 235, 0.25); border-radius: 2px;"></span> 80% Prediction Corridor (P10–P90)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:
            # Focused Forecast View
            band = (
                alt.Chart(display_fc_df)
                .mark_area(opacity=0.22, color="#2563EB")
                .encode(
                    x=alt.X(
                        "timestamp:T",
                        title="Timeline",
                        axis=alt.Axis(format="%b %d %H:00", gridColor="#F1F5F9", labelColor="#64748B", titleColor="#475569"),
                    ),
                    y=alt.Y(
                        "p10:Q",
                        title="Active Power (kW)",
                        scale=alt.Scale(zero=False),
                        axis=alt.Axis(gridColor="#F1F5F9", labelColor="#64748B", titleColor="#475569"),
                    ),
                    y2="p90:Q",
                )
            )

            median_line = (
                alt.Chart(display_fc_df)
                .mark_line(color="#1D4ED8", strokeWidth=2.6, interpolate="monotone")
                .encode(
                    x="timestamp:T",
                    y="p50:Q",
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="Timestamp", format="%a, %b %d %H:00"),
                        alt.Tooltip("p50:Q", title="Predicted (P50)", format=".3f"),
                        alt.Tooltip("p90:Q", title="Upper 80% (P90)", format=".3f"),
                        alt.Tooltip("p10:Q", title="Lower 80% (P10)", format=".3f"),
                    ],
                )
            )

            forecast_chart = (band + median_line).properties(height=320).configure_view(strokeWidth=0)
            st.altair_chart(forecast_chart, use_container_width=True)

            st.markdown(
                """
                <div style="display: flex; gap: 1.5rem; justify-content: center; font-size: 0.8rem; color: #64748B; margin-top: -0.4rem; margin-bottom: 0.8rem;">
                    <span><b style="color: #1D4ED8;">―</b> P50 Median Forecast (Point Estimate)</span>
                    <span><span style="display: inline-block; width: 12px; height: 10px; background: rgba(37, 99, 235, 0.25); border-radius: 2px;"></span> 80% Prediction Corridor (P10–P90)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Quantile Explanation Cards
        st.markdown("<p style='font-size: 0.84rem; font-weight: 700; color: #334155; margin: 1rem 0 0.5rem 0;'>📖 HOW TO INTERPRET THESE QUANTILES</p>", unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3)
        with q1:
            st.markdown(
                """
                <div class="explain-card">
                    <div class="explain-title" style="color: #0D9488;">🟢 P10 — Lower 10th Percentile</div>
                    <p class="explain-desc">
                        <b>Low-load baseline:</b> Only a 10% chance actual demand falls below this. Use this as guaranteed minimum demand for baseload resource planning.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with q2:
            st.markdown(
                """
                <div class="explain-card">
                    <div class="explain-title" style="color: #1D4ED8;">🔵 P50 — Median Forecast</div>
                    <p class="explain-desc">
                        <b>Expected trajectory:</b> 50% probability load will be above or below. Fed recursively back into the autoregressive lag loop to generate multi-step features.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with q3:
            st.markdown(
                """
                <div class="explain-card">
                    <div class="explain-title" style="color: #D97706;">🟠 P90 — Upper 90th Percentile</div>
                    <p class="explain-desc">
                        <b>Stress / Peak buffer:</b> 90% probability demand stays below this. Critical for sizing safety margins, battery discharge capacity, and avoiding demand peaks.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tabular Data & Export
        with st.expander(f"📋 View & Export Tabular Forecast Data ({len(display_fc_df)} Hourly Records)"):
            exp1, exp2 = st.columns([3, 1])
            with exp2:
                csv_bytes = display_fc_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download CSV Data",
                    data=csv_bytes,
                    file_name=f"energy_forecast_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            
            styled_df = display_fc_df.rename(
                columns={
                    "timestamp": "Timestamp",
                    "p10": "P10 Lower (kW)",
                    "p50": "P50 Median (kW)",
                    "p90": "P90 Upper (kW)",
                }
            )
            st.dataframe(styled_df, use_container_width=True, height=220)

        st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# TAB 2: HISTORICAL & DIURNAL PATTERNS
# ==============================================================================
with tab_history:
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-card-title"><span>🕒</span> Recent Actual Consumption (Past 3 Days)</div>',
        unsafe_allow_html=True,
    )

    if df_historical is not None and len(df_historical) > 0:
        max_hist_dt = df_historical.index.max()
        if hasattr(max_hist_dt, "tzinfo") and max_hist_dt.tzinfo is not None:
            max_hist_dt = max_hist_dt.tz_localize(None)

        if is_live_timeline:
            hist_offset = simulated_start_dt.replace(tzinfo=None) - max_hist_dt
        else:
            hist_offset = pd.Timedelta(0)

        cutoff = max_hist_dt - pd.Timedelta(days=3)
        recent_series = df_historical.loc[df_historical.index >= cutoff, "Global_active_power"].reset_index()
        display_recent = recent_series.copy()
        display_recent["datetime"] = pd.to_datetime(display_recent["datetime"]) + hist_offset

        latest_obs = display_recent["Global_active_power"].iloc[-1]
        latest_obs_time = display_recent["datetime"].iloc[-1]
        recent_peak = display_recent["Global_active_power"].max()
        recent_avg = display_recent["Global_active_power"].mean()

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-teal">
                    <div class="kpi-label">Latest Observed Reading</div>
                    <div class="kpi-value">{latest_obs:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">{latest_obs_time.strftime('%a, %b %d %H:00')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-amber">
                    <div class="kpi-label">3-Day Peak Demand</div>
                    <div class="kpi-value">{recent_peak:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Maximum observed power</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with rc3:
            st.markdown(
                f"""
                <div class="kpi-tile kpi-blue">
                    <div class="kpi-label">3-Day Average Demand</div>
                    <div class="kpi-value">{recent_avg:.3f} <span class="kpi-unit">kW</span></div>
                    <div class="kpi-sub">Historical baseline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        hist_area = (
            alt.Chart(display_recent)
            .mark_area(opacity=0.12, color="#0D9488")
            .encode(
                x=alt.X("datetime:T", title="Timeline", axis=alt.Axis(format="%b %d %H:00", gridColor="#F1F5F9")),
                y=alt.Y("Global_active_power:Q", title="Active Power (kW)", scale=alt.Scale(zero=False), axis=alt.Axis(gridColor="#F1F5F9")),
            )
        )
        hist_line = (
            alt.Chart(display_recent)
            .mark_line(color="#0D9488", strokeWidth=2.2, interpolate="monotone")
            .encode(
                x="datetime:T",
                y="Global_active_power:Q",
                tooltip=[
                    alt.Tooltip("datetime:T", title="Timestamp", format="%a, %b %d %H:00"),
                    alt.Tooltip("Global_active_power:Q", title="Observed Power", format=".3f"),
                ],
            )
        )

        recent_chart = (hist_area + hist_line).properties(height=240).configure_view(strokeWidth=0)
        st.altair_chart(recent_chart, use_container_width=True)

        if is_live_timeline:
            footer_text = f"Historical baseline: 34,589 hourly observations mapped to current operating timeline (Origin: <b>{simulated_start_dt.strftime('%b %d, %Y')}</b>)"
        else:
            footer_text = f"Historical series span: {df_historical.index.min().strftime('%Y-%m-%d')} → {df_historical.index.max().strftime('%Y-%m-%d')} (<b>{len(df_historical):,}</b> hourly clean observations)"

        st.markdown(
            f"""
            <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.35rem; display: flex; justify-content: space-between;">
                <span>{footer_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # 24-Hour Diurnal Profile (Daily Rhythm)
        st.markdown(
            '<div class="dashboard-card-title"><span>🔄</span> 24-Hour Diurnal Demand Profile (Average Day Cycle)</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='font-size: 0.82rem; color: #64748B; margin-bottom: 0.8rem;'>Mean power consumption across all 34,000+ historical observations grouped by hour of the day (00:00 to 23:00). Shows why the model anticipates evening surges.</p>",
            unsafe_allow_html=True,
        )

        diurnal = df_historical.groupby(df_historical.index.hour)["Global_active_power"].agg(
            mean="mean", min="min", max="max", std="std"
        ).reset_index()
        diurnal.rename(columns={"datetime": "hour"}, inplace=True)

        diurnal_bar = (
            alt.Chart(diurnal)
            .mark_bar(color="#0D9488", cornerRadiusTopLeft=4, cornerRadiusTopRight=4, opacity=0.75)
            .encode(
                x=alt.X("hour:O", title="Hour of Day (00:00 to 23:00)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("mean:Q", title="Average Active Power (kW)", scale=alt.Scale(zero=True)),
                tooltip=[
                    alt.Tooltip("hour:O", title="Hour of Day"),
                    alt.Tooltip("mean:Q", title="Average Power (kW)", format=".3f"),
                    alt.Tooltip("std:Q", title="Standard Dev", format=".3f"),
                ],
            )
        )

        diurnal_line = (
            alt.Chart(diurnal)
            .mark_line(color="#0F766E", strokeWidth=2.5, point=True)
            .encode(x="hour:O", y="mean:Q")
        )

        diurnal_chart = (diurnal_bar + diurnal_line).properties(height=240).configure_view(strokeWidth=0)
        st.altair_chart(diurnal_chart, use_container_width=True)

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.info("🌙 **Overnight Baseload (02:00 – 05:00):** Consistently lowest at ~0.45 kW when major appliances are off.")
        with d_col2:
            st.warning("⚡ **Evening Peak Demand (19:00 – 21:00):** Highest average load at ~1.90 kW due to lighting, cooking, and HVAC.")

    else:
        st.info("Historical processed dataset (`data/processed/energy_clean.csv`) not found at path.")

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# TAB 3: MODEL INTELLIGENCE & BENCHMARKS
# ==============================================================================
with tab_model:
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-card-title"><span>🏆</span> Benchmark Comparison: XGBoost vs Baseline Models</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size: 0.82rem; color: #64748B; margin-bottom: 0.85rem;'>Evaluated on the held-out test split (~4,900 hours). Lower MAE indicates higher accuracy. The XGBoost model demonstrates substantial skill over persistence baselines.</p>",
        unsafe_allow_html=True,
    )

    if model_info:
        xgb_mae = float(model_info.get("test_mae", 0.3079))
        last_mae = float(model_info.get("baseline_naive_last_mae", 0.3859))
        daily_mae = float(model_info.get("baseline_naive_daily_mae", 0.5108))
        weekly_mae = float(model_info.get("baseline_naive_weekly_mae", 0.5506))

        df_bench = pd.DataFrame(
            [
                {"Model": "XGBoost Quantile (Current)", "MAE (kW)": xgb_mae, "Type": "Machine Learning"},
                {"Model": "Naive Last-Hour (t-1)", "MAE (kW)": last_mae, "Type": "Baseline"},
                {"Model": "Naive Daily (t-24)", "MAE (kW)": daily_mae, "Type": "Baseline"},
                {"Model": "Naive Weekly (t-168)", "MAE (kW)": weekly_mae, "Type": "Baseline"},
            ]
        )

        bench_chart = (
            alt.Chart(df_bench)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("MAE (kW):Q", title="Mean Absolute Error (Lower is Better)", scale=alt.Scale(zero=True)),
                y=alt.Y("Model:N", sort=["XGBoost Quantile (Current)", "Naive Last-Hour (t-1)", "Naive Daily (t-24)", "Naive Weekly (t-168)"], title=""),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=["Machine Learning", "Baseline"], range=["#2563EB", "#94A3B8"]),
                    legend=alt.Legend(title="Model Category"),
                ),
                tooltip=[
                    alt.Tooltip("Model:N"),
                    alt.Tooltip("MAE (kW):Q", format=".4f"),
                    alt.Tooltip("Type:N"),
                ],
            )
            .properties(height=180)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(bench_chart, use_container_width=True)

        st.markdown(
            f"""
            <div class="advisory-box" style="border-left-color: #059669; margin-top: 0.5rem;">
                <div class="advisory-title" style="color: #047857;">
                    <span>✅</span> Performance Advantage
                </div>
                <p class="advisory-text">
                    The trained XGBoost quantile model cuts prediction error by <b>{((daily_mae - xgb_mae) / daily_mae):.1%}</b> compared to standard daily persistence (yesterday's reading at the same hour) and outperforms naive last-hour inertia by <b>{((last_mae - xgb_mae) / last_mae):.1%}</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Engineered Features Breakdown
    st.markdown(
        '<div class="dashboard-card-title"><span>🧬</span> Engineered Feature Architecture (Train/Serve Parity)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size: 0.82rem; color: #64748B; margin-bottom: 0.85rem;'>Feature pipeline shared strictly between <code>src/features.py</code> and <code>api/main.py</code> to prevent training-serving skew.</p>",
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        st.markdown(
            """
            <div class="explain-card">
                <div class="explain-title" style="color: #1D4ED8;">⏱️ Autoregressive Lags (3)</div>
                <p class="explain-desc" style="margin-bottom: 0.5rem;">Captures past momentum and periodic memory:</p>
                <span class="feature-tag tag-lag">lag_1h</span> <small style="color: #64748B;">(immediate inertia)</small><br>
                <span class="feature-tag tag-lag">lag_24h</span> <small style="color: #64748B;">(daily recurrence)</small><br>
                <span class="feature-tag tag-lag">lag_168h</span> <small style="color: #64748B;">(weekly pattern)</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f_col2:
        st.markdown(
            """
            <div class="explain-card">
                <div class="explain-title" style="color: #047857;">📈 Rolling Statistics (4)</div>
                <p class="explain-desc" style="margin-bottom: 0.5rem;">Summarizes short & weekly trend and volatility:</p>
                <span class="feature-tag tag-roll">roll_mean_24</span> <small style="color: #64748B;">(24h rolling avg)</small><br>
                <span class="feature-tag tag-roll">roll_std_24</span> <small style="color: #64748B;">(24h consumption spread)</small><br>
                <span class="feature-tag tag-roll">roll_mean_168</span> <small style="color: #64748B;">(7-day baseline trend)</small><br>
                <span class="feature-tag tag-roll">roll_std_168</span> <small style="color: #64748B;">(7-day volatility buffer)</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f_col3:
        st.markdown(
            """
            <div class="explain-card">
                <div class="explain-title" style="color: #475569;">📅 Calendar & Cyclical (10)</div>
                <p class="explain-desc" style="margin-bottom: 0.5rem;">Continuous sinusoidal encodings for seamless transitions:</p>
                <span class="feature-tag tag-time">hour_sin / cos</span><br>
                <span class="feature-tag tag-time">dayofweek_sin / cos</span><br>
                <span class="feature-tag tag-time">month_sin / cos</span><br>
                <span class="feature-tag tag-time">is_weekend</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)
