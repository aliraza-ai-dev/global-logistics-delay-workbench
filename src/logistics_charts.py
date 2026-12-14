import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_daily_cost_and_delay(trend_df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot daily freight cost and 5-day rolling average delay."""
    labels = trend_df["dispatch_date"].dt.strftime("%m-%d")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(labels, trend_df["total_cost"], alpha=0.45, color="#2563EB", width=0.5, label="Daily Freight Cost ($)")
    ax2 = ax.twinx()
    ax2.plot(labels, trend_df["avg_5d_delay"], marker="o", linewidth=2.2, color="#DC2626", label="5d Avg Delay (Days)")
    ax.set_title("Daily Freight Cost & 5-Day Rolling Delay")
    ax.set_xlabel("Dispatch Date")
    ax.set_ylabel("Freight Cost ($)")
    ax2.set_ylabel("Delay (Days)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig, ax


def plot_mode_scenario_costs(mode_df: pd.DataFrame, shocks: list[dict]) -> tuple[plt.Figure, plt.Axes]:
    """Compare freight costs across transport modes under disruption scenarios."""
    cols = ["stressed_cost_usd_" + sc["scenario_name"].lower().replace(" ", "_").replace("&", "and") for sc in shocks]
    avail = [c for c in cols if c in mode_df.columns]
    melted = mode_df.melt(id_vars="transport_mode", value_vars=avail, var_name="scenario", value_name="stressed_cost")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=melted, x="transport_mode", y="stressed_cost", hue="scenario", palette="Set2", ax=ax)
    ax.set_title("Freight Cost ($) by Transport Mode & Scenario")
    ax.set_xlabel("Transport Mode")
    ax.set_ylabel("Freight Cost ($)")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    return fig, ax


def plot_delay_by_mode_box(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Show shipment delay distribution across transport modes."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.boxplot(data=df, x="transport_mode", y="delay_days", hue="transport_mode", palette="pastel", legend=False, ax=ax)
    ax.axhline(3.0, color="#DC2626", linestyle="--", linewidth=1.2, label="High Delay (3d)")
    ax.set_title("Delay (Days) Distribution by Mode")
    ax.set_xlabel("Transport Mode")
    ax.set_ylabel("Delay (Days)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig, ax


def plot_reliability_vs_delay(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot carrier reliability index against shipment delay colored by high-delay flag."""
    sample = df.sample(min(len(df), 500), random_state=1010)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.scatterplot(
        data=sample,
        x="carrier_reliability_idx",
        y="delay_days",
        hue="high_delay_flag",
        alpha=0.72,
        palette="coolwarm",
        ax=ax,
    )
    ax.set_title("Carrier Reliability vs. Shipment Delay")
    ax.set_xlabel("Carrier Reliability Index")
    ax.set_ylabel("Delay (Days)")
    plt.tight_layout()
    return fig, ax


def plot_corridor_mode_heatmap(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot heatmap of average delay (days) across trade corridors and transport modes."""
    piv = pd.pivot_table(df, values="delay_days", index="corridor", columns="transport_mode", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.4, ax=ax)
    ax.set_title("Avg Delay (Days): Corridor vs. Mode")
    ax.set_xlabel("Transport Mode")
    ax.set_ylabel("Corridor")
    plt.tight_layout()
    return fig, ax


def plot_cost_per_kg_by_tier(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot average cost per kg by carrier tier and on-time flag."""
    grp = df.groupby(["carrier_tier", "on_time_flag"], as_index=False)["effective_cost_per_kg"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=grp, x="carrier_tier", y="effective_cost_per_kg", hue="on_time_flag", palette="viridis", ax=ax)
    ax.set_title("Avg Cost / kg ($) by Carrier Tier & On-Time Flag")
    ax.set_xlabel("Carrier Tier")
    ax.set_ylabel("Cost per kg ($)")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    return fig, ax