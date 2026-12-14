from pathlib import Path
from src.logistics_metrics import summarize_logistics_kpis
from src.logistics_prep import (
    audit_and_merge_logistics,
    clean_and_engineer_logistics,
    load_logistics_raw,
    prepare_logistics_sources,
)


def test_logistics_pipeline_end_to_end(tmp_path: Path):
    paths = prepare_logistics_sources(tmp_path, seed=1010)
    lanes_raw, tracking_raw, shocks = load_logistics_raw(paths)
    merged, audit = audit_and_merge_logistics(lanes_raw, tracking_raw)
    clean_df, audit = clean_and_engineer_logistics(merged, shocks, audit)

    assert len(clean_df) > 0
    assert audit["remaining_nans"] == 0
    assert (clean_df["weight_kg"] > 0).all()
    assert (clean_df["freight_cost_usd"] >= 0).all()

    kpis = summarize_logistics_kpis(clean_df, shocks, "Baseline Operations")
    assert kpis["unique_lanes"] == 150