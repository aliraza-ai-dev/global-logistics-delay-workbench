from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd


def prepare_logistics_sources(data_dir: Path, seed: int = 1010) -> dict[str, Path]:
    """Generate multi-source logistics data (CSV, SQLite, JSON) with messy edge cases."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    csv_path = data_dir / "lanes_carriers.csv"
    db_path = data_dir / "shipment_tracking.db"
    json_path = data_dir / "disruption_scenarios.json"

    n_lanes = 150
    modes = ["Ocean Freight", "Air Cargo", "Rail", "Road Freight"]
    corridors = ["Asia-EU", "Trans-Pacific", "Intra-Asia", "North America"]
    base_sla_days = {"Ocean Freight": 24.0, "Air Cargo": 3.0, "Rail": 12.0, "Road Freight": 5.0}
    rate_per_kg = {"Ocean Freight": 1.4, "Air Cargo": 6.8, "Rail": 2.3, "Road Freight": 2.9}

    chosen_modes = rng.choice(modes, size=n_lanes, p=[0.36, 0.18, 0.16, 0.30])
    sla_days = np.array([base_sla_days[m] for m in chosen_modes])
    rates = np.array([round(rate_per_kg[m] * float(rng.uniform(0.85, 1.25)), 2) for m in chosen_modes])

    lanes = pd.DataFrame({
        "lane_id": [f"LN-{i:04d}" for i in range(1, n_lanes + 1)],
        "corridor": rng.choice(corridors, size=n_lanes, p=[0.32, 0.30, 0.20, 0.18]),
        "transport_mode": chosen_modes,
        "carrier_tier": rng.choice(["Tier-1 Global", "Regional Specialist", "Spot Broker"], size=n_lanes, p=[0.45, 0.35, 0.20]),
        "sla_transit_days": sla_days,
        "rate_per_kg_usd": rates,
        "carrier_reliability_idx": np.round(rng.normal(loc=0.82, scale=0.12, size=n_lanes), 3),
    })

    lanes.loc[rng.choice(n_lanes, size=10, replace=False), "carrier_reliability_idx"] = np.nan
    lanes.loc[rng.choice(n_lanes, size=4, replace=False), "rate_per_kg_usd"] = -2.5
    lanes = pd.concat([lanes, lanes.iloc[[0, 15, 62]]], ignore_index=True)
    lanes.to_csv(csv_path, index=False)

    dates = pd.date_range("2026-10-01", periods=16, freq="D")
    rows = []
    for _, lrow in lanes.drop_duplicates("lane_id").iterrows():
        sla = float(lrow["sla_transit_days"])
        rate = max(0.5, float(abs(lrow["rate_per_kg_usd"])))
        rel_raw = lrow["carrier_reliability_idx"]
        low_rel = bool(pd.isna(rel_raw) or float(rel_raw) < 0.72)

        for dt in dates:
            raw_kg = float(rng.normal(1800.0 if lrow["transport_mode"] != "Air Cargo" else 650.0, 420.0))
            if rng.random() < 0.015:
                weight_kg = -120.0
            elif rng.random() < 0.025:
                weight_kg = np.nan
            else:
                weight_kg = round(max(50.0, raw_kg), 1)

            delay_mean = (2.8 if low_rel else 0.8) + (1.5 if lrow["carrier_tier"] == "Spot Broker" else 0.0)
            delay_days = round(max(0.0, float(rng.normal(delay_mean, 1.8))), 1)
            actual_days = round(sla + delay_days, 1)

            if pd.notna(weight_kg) and float(weight_kg) > 0:
                fuel_surcharge = 1.0 + max(0.0, delay_days) * 0.03
                freight_cost = round(float(weight_kg) * rate * fuel_surcharge, 2)
            else:
                freight_cost = np.nan

            if rng.random() < 0.015 and pd.notna(freight_cost):
                freight_cost = -85.0

            on_time = int(actual_days <= sla + 1.0)
            rows.append((lrow["lane_id"], dt.strftime("%Y-%m-%d"), weight_kg, actual_days, delay_days, freight_cost, on_time))

    tracking = pd.DataFrame(
        rows,
        columns=["lane_id", "dispatch_date", "weight_kg", "actual_transit_days", "delay_days", "freight_cost_usd", "on_time_flag"],
    )
    tracking = pd.concat([tracking, tracking.iloc[[1, 33, 98, 210]]], ignore_index=True)

    with sqlite3.connect(db_path) as conn:
        tracking.to_sql("shipment_tracking", conn, if_exists="replace", index=False)

    scenarios = [
        {"scenario_name": "Baseline Operations", "delay_add_days": 0.0, "cost_mult": 1.00},
        {"scenario_name": "Port Congestion & Fuel Spike", "delay_add_days": 3.5, "cost_mult": 1.22},
        {"scenario_name": "Severe Weather & Air Closure", "delay_add_days": 6.0, "cost_mult": 1.40},
    ]
    json_path.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

    return {"csv": csv_path, "db": db_path, "json": json_path}


def load_logistics_raw(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Load lane/carrier CSV, SQLite shipment tracking, and JSON disruption scenarios."""
    lanes_raw = pd.read_csv(paths["csv"])
    with sqlite3.connect(paths["db"]) as conn:
        tracking_raw = pd.read_sql("SELECT * FROM shipment_tracking", conn)
    scenarios = json.loads(paths["json"].read_text(encoding="utf-8"))
    return lanes_raw, tracking_raw, scenarios


def audit_and_merge_logistics(
    lanes_raw: pd.DataFrame,
    tracking_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Audit raw issues across sources and merge shipment tracking with lane/carrier master data."""
    audit = {
        "lanes_raw_rows": int(len(lanes_raw)),
        "tracking_raw_rows": int(len(tracking_raw)),
        "lanes_duplicates": int(lanes_raw.duplicated().sum()),
        "tracking_duplicates": int(tracking_raw.duplicated().sum()),
        "invalid_rate_per_kg": int((lanes_raw["rate_per_kg_usd"] <= 0).sum()),
        "missing_reliability_idx": int(lanes_raw["carrier_reliability_idx"].isna().sum()),
        "negative_weight_kg": int((tracking_raw["weight_kg"] < 0).sum()),
        "missing_freight_cost": int(tracking_raw["freight_cost_usd"].isna().sum()),
        "negative_freight_cost": int((tracking_raw["freight_cost_usd"] < 0).sum()),
    }

    lanes_clean = lanes_raw.drop_duplicates(subset=["lane_id"], keep="first").copy()
    track_clean = tracking_raw.drop_duplicates().copy()

    merged = pd.merge(track_clean, lanes_clean, on="lane_id", how="left")
    audit["merged_rows"] = int(len(merged))
    return merged, audit


def clean_and_engineer_logistics(
    merged_df: pd.DataFrame,
    scenarios: list[dict],
    audit: dict,
) -> tuple[pd.DataFrame, dict]:
    """Sanitize invalid/missing values and engineer delay, cost/kg, rolling trends, Z-scores & shocks."""
    df = (
        merged_df.assign(
            dispatch_date=lambda d: pd.to_datetime(d["dispatch_date"]),
            rate_per_kg_usd=lambda d: d["rate_per_kg_usd"].where(d["rate_per_kg_usd"] > 0, np.nan),
            carrier_reliability_idx=lambda d: d["carrier_reliability_idx"].clip(0.0, 1.0),
            weight_kg=lambda d: d["weight_kg"].where(d["weight_kg"] > 0, np.nan),
            delay_days=lambda d: d["delay_days"].clip(lower=0.0),
            freight_cost_usd=lambda d: d["freight_cost_usd"].where(d["freight_cost_usd"] >= 0, np.nan),
        )
        .sort_values(["lane_id", "dispatch_date"])
        .reset_index(drop=True)
    )

    df["rate_per_kg_usd"] = (
        df["rate_per_kg_usd"]
        .fillna(df.groupby("transport_mode")["rate_per_kg_usd"].transform("median"))
        .fillna(2.5)
        .round(2)
    )
    df["carrier_reliability_idx"] = (
        df["carrier_reliability_idx"]
        .fillna(df.groupby("carrier_tier")["carrier_reliability_idx"].transform("median"))
        .fillna(0.80)
        .round(3)
    )
    df["weight_kg"] = (
        df["weight_kg"]
        .fillna(df.groupby("lane_id")["weight_kg"].transform("median"))
        .fillna(1000.0)
        .round(1)
    )
    df["freight_cost_usd"] = (
        df["freight_cost_usd"]
        .fillna(df["weight_kg"] * df["rate_per_kg_usd"])
        .round(2)
    )

    g = df.groupby("lane_id")
    df["delay_5d_avg"] = g["delay_days"].transform(lambda s: s.rolling(5, min_periods=1).mean()).round(2)
    df["cost_5d_sum"] = g["freight_cost_usd"].transform(lambda s: s.rolling(5, min_periods=1).sum()).round(2)

    delay_mean = df["delay_days"].mean()
    delay_std = df["delay_days"].std() if df["delay_days"].std() > 0 else 1.0

    df = df.assign(
        effective_cost_per_kg=lambda d: np.where(d["weight_kg"] > 0, d["freight_cost_usd"] / d["weight_kg"], 0.0).round(2),
        z_delay=((df["delay_days"] - delay_mean) / delay_std).round(2),
        high_delay_flag=lambda d: ((d["delay_days"] >= 3.0) | (d["on_time_flag"] == 0)).astype(int),
    )

    for sc in scenarios:
        col_name = "stressed_cost_usd_" + sc["scenario_name"].lower().replace(" ", "_").replace("&", "and")
        penalty_mult = 1.0 + (sc["delay_add_days"] * 0.025)
        df[col_name] = (df["freight_cost_usd"] * sc["cost_mult"] * penalty_mult).round(2)

    audit["clean_rows"] = int(len(df))
    audit["remaining_nans"] = int(df.isna().sum().sum())
    return df, audit