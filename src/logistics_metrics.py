import pandas as pd


def _sc_col(scenario_name: str) -> str:
    return "stressed_cost_usd_" + scenario_name.lower().replace(" ", "_").replace("&", "and")


def summarize_logistics_kpis(df: pd.DataFrame, shocks: list[dict], active_scenario: str) -> dict:
    """Compute freight spend, on-time rate, average delay, high-delay share, and stressed cost."""
    col = _sc_col(active_scenario)
    stressed_cost = float(df[col].sum()) if col in df.columns else 0.0

    return {
        "rows": int(len(df)),
        "unique_lanes": int(df["lane_id"].nunique()),
        "total_freight_cost": round(float(df["freight_cost_usd"].sum()), 2),
        "on_time_rate_pct": round(float(df["on_time_flag"].mean() * 100.0), 2),
        "avg_delay_days": round(float(df["delay_days"].mean()), 2),
        "high_delay_rate_pct": round(float(df["high_delay_flag"].mean() * 100.0), 2),
        "active_stressed_cost": round(stressed_cost, 2),
    }


def build_mode_summary(df: pd.DataFrame, shocks: list[dict]) -> pd.DataFrame:
    """Summarize freight cost, cost/kg, delay, reliability, and scenario cost by transport mode."""
    summary = (
        df.groupby("transport_mode", as_index=False)
        .agg(
            lanes=("lane_id", "nunique"),
            total_freight_cost=("freight_cost_usd", "sum"),
            avg_cost_per_kg=("effective_cost_per_kg", "mean"),
            avg_delay_days=("delay_days", "mean"),
            on_time_rate=("on_time_flag", "mean"),
            avg_reliability=("carrier_reliability_idx", "mean"),
        )
        .sort_values("total_freight_cost", ascending=False)
        .reset_index(drop=True)
    )

    for sc in shocks:
        col = _sc_col(sc["scenario_name"])
        if col in df.columns:
            sc_df = df.groupby("transport_mode", as_index=False)[col].sum()
            summary = summary.merge(sc_df, on="transport_mode", how="left")

    return summary.round({
        "total_freight_cost": 2,
        "avg_cost_per_kg": 2,
        "avg_delay_days": 2,
        "on_time_rate": 4,
        "avg_reliability": 3,
    })


def build_daily_logistics_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Build daily freight cost, average delay, and 5-day rolling delay trend."""
    return (
        df.groupby("dispatch_date", as_index=False)
        .agg(
            total_cost=("freight_cost_usd", "sum"),
            avg_delay_days=("delay_days", "mean"),
            avg_5d_delay=("delay_5d_avg", "mean"),
            on_time_rate=("on_time_flag", "mean"),
        )
        .sort_values("dispatch_date")
        .reset_index(drop=True)
        .round({"total_cost": 2, "avg_delay_days": 2, "avg_5d_delay": 2, "on_time_rate": 4})
    )


def build_lane_watchlist(df: pd.DataFrame, min_reliability: float = 0.0) -> pd.DataFrame:
    """Rank lanes by high-delay occurrences, delay Z-score, and freight spend."""
    w = (
        df.groupby(["lane_id", "corridor", "transport_mode", "carrier_tier"], as_index=False)
        .agg(
            reliability_idx=("carrier_reliability_idx", "mean"),
            total_freight_cost=("freight_cost_usd", "sum"),
            avg_delay_days=("delay_days", "mean"),
            z_delay=("z_delay", "mean"),
            high_delay_shipments=("high_delay_flag", "sum"),
        )
    )
    if min_reliability > 0:
        w = w[w["reliability_idx"] >= min_reliability]
    return (
        w.sort_values(["high_delay_shipments", "z_delay", "total_freight_cost"], ascending=[False, False, False])
        .reset_index(drop=True)
        .round({"reliability_idx": 3, "total_freight_cost": 2, "avg_delay_days": 2, "z_delay": 2})
    )