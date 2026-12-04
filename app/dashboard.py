from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # local shared/ for standalone + Streamlit Cloud
from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: E402

st.set_page_config(page_title="Earnings 8-K NLP Event Study", layout="wide")
st.markdown(
    f"<style>.stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}</style>",
    unsafe_allow_html=True,
)
st.title("Earnings 8-K NLP Event Study")
st.caption("SEC EDGAR Item 2.02 tone → Databento market-adjusted event returns")

out = ROOT / "outputs"
if not (out / "meta.json").exists():
    st.warning("Run `python 12_qr_earnings_nlp/scripts/run_mvp.py` first.")
    st.stop()

meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
summary = pd.read_csv(out / "model_summary.csv")
yearly = pd.read_csv(out / "yearly_ic.csv")
placebo = pd.read_csv(out / "placebo_pre_event.csv")
panel = pd.read_parquet(out / "event_panel.parquet")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Events", meta["n_events"])
c2.metric("OOS sup CAR IC", f"{meta['oos_sup_car_ic']:.3f}")
c3.metric("OOS LM CAR IC", f"{meta['oos_lm_car_ic']:.3f}")
c4.metric("Sup − LM IC", f"{meta['oos_sup_minus_lm_ic']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["OOS comparison", "Yearly IC", "Scatter", "Memo"])

with tab1:
    oos = summary.loc[(summary["split"] == "oos")]
    fig = px.bar(
        oos,
        x="model",
        y="rank_ic",
        color="ret",
        barmode="group",
        title="OOS rank IC by model and return window",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(summary, use_container_width=True)
    st.subheader("Pre-event placebo (OOS)")
    st.dataframe(placebo, use_container_width=True)

with tab2:
    fig = px.line(
        yearly,
        x="year",
        y=["ic_lm_car", "ic_sup_car"],
        markers=True,
        title="Yearly CAR rank IC",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    fig = px.scatter(
        panel,
        x="sup_score",
        y="car",
        color="ticker",
        title="Supervised tone vs CAR[-1,+1]",
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown((out / "RESEARCH_MEMO.md").read_text(encoding="utf-8"))
