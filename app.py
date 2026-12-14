from pathlib import Path
import seaborn as sns
import streamlit as st
from src.logistics_charts import (
    plot_corridor_mode_heatmap,
    plot_cost_per_kg_by_tier,
    plot_daily_cost_and_delay,
    plot_delay_by_mode_box,
    plot_mode_scenario_costs,
    plot_reliability_vs_delay,
)
from src.logistics_metrics import (
    build_daily_logistics_trend,
    build_lane_watchlist,
    build_mode_summary,
    summarize_logistics_kpis,
)
from src.logistics_prep import (
    audit_and_merge_logistics,
    clean_and_engineer_logistics,
    load_logistics_raw,
    prepare_logistics_sources,
)

st.set_page_config(page_title="Global Logistics Delay & Cost Risk Workbench", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_logistics_data():
    base_dir = Path(__file__).resolve().parent
    paths = prepare_logistics_sources(base_dir / "data", seed=1010)
    lanes_raw, tracking_raw, shocks = load_logistics_raw(paths)
    merged, audit = audit_and_merge_logistics(lanes_raw, tracking_raw)
    clean_df, audit = clean_and_engineer_logistics(merged, shocks, audit)
    return clean_df, shocks, audit


df, shocks, audit = get_logistics_data()

st.title("Global Logistics Delay, Freight Cost & Carrier Reliability Workbench")
st.caption("Supply Chain & Logistics Analytics • Multi-Source Data (CSV + SQLite + JSON)")

st.sidebar.header("Logistics & Disruption Controls")
modes = sorted(df["transport_mode"].unique())
corridors = sorted(df["corridor"].unique())
scenario_names = [sc["scenario_name"] for sc in shocks]

sel_modes = st.sidebar.multiselect("Transport Mode", modes, default=modes)
sel_corridors = st.sidebar.multiselect("Trade Corridor", corridors, default=corridors)
active_scenario = st.sidebar.selectbox("Disruption Scenario", scenario_names, index=0)
min_rel = st.sidebar.slider("Watchlist Min Carrier Reliability", min_value=0.0, max_value=0.95, value=0.0, step=0.05)
only_high_delay = st.sidebar.checkbox("Only High-Delay Shipments", value=False)

sub = df[df["transport_mode"].isin(sel_modes) & df["corridor"].isin(sel_corridors)]
if only_high_delay:
    sub = sub[sub["high_delay_flag"] == 1]

if sub.empty:
    st.warning("No shipment records match the selected filters.")
    st.stop()

kpis = summarize_logistics_kpis(sub, shocks, active_scenario)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Freight Cost", f"${kpis['total_freight_cost']:,.0f}")
c2.metric("On-Time Rate", f"{kpis['on_time_rate_pct']:.2f}%")
c3.metric("Avg Delay", f"{kpis['avg_delay_days']:.2f} d")
c4.metric("High-Delay Share", f"{kpis['high_delay_rate_pct']:.2f}%")
c5.metric(f"Cost ({active_scenario})", f"${kpis['active_stressed_cost']:,.0f}")

tab_ov, tab_vis, tab_tbl, tab_code = st.tabs([
    "Overview",
    "Visual Analytics (6 Charts)",
    "Logistics Tables & Audit",
    "Source Code",
])

with tab_ov:
    st.subheader("Problem")
    st.write(
        "Global supply chains face transit delays, fuel and surcharge spikes, and uneven carrier reliability "
        "across ocean, air, rail, and road corridors. Relying on headline freight spend can hide high-delay "
        "lanes and severe cost escalation during port congestion or weather disruptions."
    )
    st.subheader("Solution")
    st.write(
        "This workbench unifies lane/carrier CSV master data, SQLite shipment tracking logs, and JSON disruption "
        "scenarios, calculates delay Z-scores, cost per kg, rolling trends, and scenario freight costs, and "
        "provides interactive filtering and lane watchlists."
    )
    st.subheader("Process")
    st.markdown(
        "- **1. Multi-Source Load & Audit (`src/logistics_prep.py`):** Load lane CSV, SQLite tracking logs, and JSON scenarios; audit duplicates, invalid rates, missing reliability, and negative weight/cost; deduplicate lanes before merging.\n"
        "- **2. Clean & Engineer Logistics Metrics:** Sanitize invalid records, impute missing values by mode/tier/lane median, and compute effective cost/kg, rolling 5-day delay/cost, delay Z-scores, and scenario-stressed costs.\n"
        "- **3. Visualize, Rank & Inspect:** Explore 6 visual charts, mode scenario tables, corridor-mode heatmaps, lane watchlists, audit JSON, and source code."
    )

with tab_vis:
    trend_df = build_daily_logistics_trend(sub)
    mode_df = build_mode_summary(sub, shocks)

    r1_l, r1_r = st.columns(2)
    with r1_l:
        fig, _ = plot_daily_cost_and_delay(trend_df)
        st.pyplot(fig)
    with r1_r:
        fig, _ = plot_mode_scenario_costs(mode_df, shocks)
        st.pyplot(fig)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig, _ = plot_delay_by_mode_box(sub)
        st.pyplot(fig)
    with r2_r:
        fig, _ = plot_reliability_vs_delay(sub)
        st.pyplot(fig)

    r3_l, r3_r = st.columns(2)
    with r3_l:
        fig, _ = plot_corridor_mode_heatmap(sub)
        st.pyplot(fig)
    with r3_r:
        fig, _ = plot_cost_per_kg_by_tier(sub)
        st.pyplot(fig)

with tab_tbl:
    st.subheader("Transport Mode & Disruption Cost Summary")
    st.dataframe(build_mode_summary(sub, shocks), use_container_width=True)

    st.subheader("High-Risk Lane Watchlist")
    st.dataframe(build_lane_watchlist(sub, min_reliability=min_rel), use_container_width=True)

    st.subheader("Data Quality Audit")
    st.json(audit)

with tab_code:
    selected_mod = st.selectbox(
        "Inspect module",
        ["src/logistics_prep.py", "src/logistics_metrics.py", "src/logistics_charts.py"],
    )
    mod_path = Path(__file__).resolve().parent / selected_mod
    st.code(mod_path.read_text(encoding="utf-8"), language="python")