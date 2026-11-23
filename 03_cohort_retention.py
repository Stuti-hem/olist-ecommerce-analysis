"""Cohort retention for delivered Olist orders.

Identity is customer_unique_id. Each customer is assigned to the YYYY-MM month
of their first delivered order (order_purchase_timestamp).

Repeat purchase, overall and by cohort, means more than one delivered order
anywhere in the observed history.

Monthly retention at offset k is the share of the cohort with at least one
later delivered order in calendar month acquisition_month + k. Offsets run
from +1 through +12. A cell is left blank when that target month is not fully
observed. The extract ends 2018-08-29, so August 2018 is not a complete month
and the last fully observed month is July 2018.

90-day and 180-day cumulative repeat rates are the share of the cohort whose
second delivered order falls on or before first_purchase + 90 (or 180) days.
A cohort is ranked only when every customer in it has had that full window,
including a customer who bought on the last day of the acquisition month.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
ORDERS_PATH = ROOT / "processed" / "orders_enriched.csv"
OUTPUT_PATH = ROOT / "outputs" / "cohort_retention.csv"
CHART_PATH = ROOT / "charts" / "cohort_heatmap.png"

OFFSETS = list(range(1, 13))
WINDOWS = (90, 180)


def load_orders():
    orders = pd.read_csv(ORDERS_PATH, parse_dates=["order_purchase_timestamp"])
    if not (orders["order_status"] == "delivered").all():
        raise ValueError("orders_enriched.csv contains orders that are not delivered")
    if orders["order_id"].duplicated().any():
        raise ValueError("orders_enriched.csv has duplicate order_id rows")
    if orders["customer_unique_id"].isna().any():
        raise ValueError("customer_unique_id has missing values")
    return orders.sort_values(
        ["customer_unique_id", "order_purchase_timestamp", "order_id"]
    ).reset_index(drop=True)


def last_full_month(observation_end):
    """Last calendar month that ended on or before the last purchase timestamp."""
    month_end = observation_end.normalize() + pd.offsets.MonthEnd(0)
    period = observation_end.to_period("M")
    if observation_end.normalize() < month_end.normalize():
        return period - 1
    return period


def customer_table(orders):
    counts = orders.groupby("customer_unique_id").agg(
        first_purchase=("order_purchase_timestamp", "min"),
        delivered_orders=("order_id", "nunique"),
    )
    # nth keeps the original row index, so put the customer key back before joining.
    second = (
        orders.groupby("customer_unique_id", sort=False)
        .nth(1)
        .set_index("customer_unique_id")["order_purchase_timestamp"]
        .rename("second_purchase")
    )
    customers = counts.join(second)
    customers["acquisition_month"] = customers["first_purchase"].dt.to_period("M")
    customers["repeat_customer"] = customers["delivered_orders"] > 1
    for days in WINDOWS:
        customers[f"repeat_{days}d"] = customers["second_purchase"].notna() & (
            customers["second_purchase"] <= customers["first_purchase"] + pd.Timedelta(days=days)
        )
    return customers.reset_index()


def cohort_is_eligible(acquisition_month, observation_end, days):
    """True when a purchase on the last day of the month still has `days` of follow-up."""
    month_closed = acquisition_month.to_timestamp(how="start") + pd.offsets.MonthBegin(1)
    return month_closed + pd.Timedelta(days=days) - pd.Timedelta(seconds=1) <= observation_end


def retention_matrix(orders, customers, observation_end):
    activity = orders.merge(
        customers[["customer_unique_id", "acquisition_month", "first_purchase"]],
        on="customer_unique_id",
        how="left",
    )
    order_ord = activity["order_purchase_timestamp"].dt.year * 12 + activity["order_purchase_timestamp"].dt.month
    acq_ord = activity["acquisition_month"].dt.year * 12 + activity["acquisition_month"].dt.month
    activity["month_offset"] = order_ord - acq_ord

    returning = (
        activity.loc[activity["month_offset"].isin(OFFSETS), ["customer_unique_id", "acquisition_month", "month_offset"]]
        .drop_duplicates()
    )
    counts = (
        returning.groupby(["acquisition_month", "month_offset"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=OFFSETS, fill_value=0)
    )
    sizes = customers.groupby("acquisition_month").size().rename("cohort_customers")
    counts = counts.reindex(sizes.index, fill_value=0)
    rates = counts.div(sizes, axis=0)

    last_full = last_full_month(observation_end)
    for offset in OFFSETS:
        target = rates.index + offset
        rates.loc[target > last_full, offset] = np.nan
    rates.columns = [f"retention_month_{offset:02d}" for offset in OFFSETS]
    return rates, last_full


def build_cohort_table(customers, rates, observation_end):
    cohort = customers.groupby("acquisition_month").agg(
        cohort_customers=("customer_unique_id", "size"),
        repeat_customers=("repeat_customer", "sum"),
        repeat_customers_90d=("repeat_90d", "sum"),
        repeat_customers_180d=("repeat_180d", "sum"),
    )
    cohort["repeat_purchase_rate"] = cohort["repeat_customers"] / cohort["cohort_customers"]
    cohort = cohort.join(rates)

    for days in WINDOWS:
        eligible = pd.Series(
            {month: cohort_is_eligible(month, observation_end, days) for month in cohort.index},
            name=f"eligible_{days}d",
        )
        cohort[f"eligible_{days}d"] = eligible
        rate = cohort[f"repeat_customers_{days}d"] / cohort["cohort_customers"]
        cohort[f"repeat_rate_{days}d"] = rate.where(cohort[f"eligible_{days}d"])
        cohort[f"rank_{days}d"] = cohort[f"repeat_rate_{days}d"].rank(ascending=False, method="min")

    rate_cols = [
        "repeat_purchase_rate",
        "repeat_rate_90d",
        "repeat_rate_180d",
        *[f"retention_month_{offset:02d}" for offset in OFFSETS],
    ]
    cohort[rate_cols] = cohort[rate_cols].round(6)
    for days in WINDOWS:
        cohort[f"rank_{days}d"] = cohort[f"rank_{days}d"].astype("Int64")
        cohort[f"repeat_customers_{days}d"] = cohort[f"repeat_customers_{days}d"].astype(int)
    cohort["repeat_customers"] = cohort["repeat_customers"].astype(int)
    cohort["cohort_customers"] = cohort["cohort_customers"].astype(int)

    cohort = cohort.reset_index()
    cohort["acquisition_month"] = cohort["acquisition_month"].astype(str)
    columns = [
        "acquisition_month",
        "cohort_customers",
        "repeat_customers",
        "repeat_purchase_rate",
        *[f"retention_month_{offset:02d}" for offset in OFFSETS],
        "repeat_customers_90d",
        "repeat_rate_90d",
        "eligible_90d",
        "rank_90d",
        "repeat_customers_180d",
        "repeat_rate_180d",
        "eligible_180d",
        "rank_180d",
    ]
    return cohort[columns]


def save_heatmap(cohort, last_full, observation_end):
    rate_cols = [f"retention_month_{offset:02d}" for offset in OFFSETS]
    matrix = cohort.set_index("acquisition_month")[rate_cols].copy()
    matrix.columns = [f"+{offset}" for offset in OFFSETS]
    sizes = cohort.set_index("acquisition_month")["cohort_customers"]
    matrix.index = [f"{month}  (n={sizes.loc[month]:,})" for month in matrix.index]

    large = matrix.loc[sizes.values >= 100]
    finite = large.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    vmax = float(finite.max()) if len(finite) else float(np.nanmax(matrix.to_numpy(dtype=float)))

    annot = matrix.map(lambda value: "" if pd.isna(value) else f"{value:.1%}")
    fig, ax = plt.subplots(figsize=(14, 10))
    heatmap = sns.heatmap(
        matrix,
        ax=ax,
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        annot=annot,
        fmt="",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Share of cohort with an order in that month"},
        mask=matrix.isna(),
    )
    heatmap.collections[0].colorbar.ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _pos: f"{value:.1%}")
    )
    ax.set_title(
        "Monthly retention by acquisition cohort\n"
        "Percent of customers with another delivered order in month +1 to +12. "
        f"Blank cells are not fully observed (last complete month: {last_full}).",
        loc="left",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Months after the acquisition month")
    ax.set_ylabel("Acquisition month (first delivered order)")
    fig.text(
        0.01,
        0.01,
        "Source: processed/orders_enriched.csv, delivered orders, customer_unique_id. "
        f"Observation end {observation_end:%Y-%m-%d %H:%M}. "
        f"Color scale capped at {vmax:.1%}, the highest fully observed cell among cohorts with at least 100 customers. "
        "Annotated percents are uncapped.",
        ha="left",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_ranking(cohort, days):
    eligible = cohort.loc[cohort[f"eligible_{days}d"]].sort_values(
        [f"rank_{days}d", "acquisition_month"]
    )
    print(f"{days}-day cumulative repeat rate, eligible cohorts (rank 1 is highest)")
    print(
        eligible[
            [
                "acquisition_month",
                "cohort_customers",
                f"repeat_customers_{days}d",
                f"repeat_rate_{days}d",
                f"rank_{days}d",
            ]
        ].to_string(index=False)
    )
    excluded = cohort.loc[~cohort[f"eligible_{days}d"], "acquisition_month"].tolist()
    print(f"Excluded for a short window: {', '.join(excluded) if excluded else 'none'}")
    print()


def main():
    orders = load_orders()
    observation_end = orders["order_purchase_timestamp"].max()
    customers = customer_table(orders)
    rates, last_full = retention_matrix(orders, customers, observation_end)
    cohort = build_cohort_table(customers, rates, observation_end)

    if cohort["cohort_customers"].sum() != customers["customer_unique_id"].nunique():
        raise ValueError("Cohort sizes do not add up to unique customers")
    if cohort["repeat_customers"].sum() != int(customers["repeat_customer"].sum()):
        raise ValueError("Cohort repeat counts do not add up")
    matched_seconds = int(customers["second_purchase"].notna().sum())
    if matched_seconds != int(customers["repeat_customer"].sum()):
        raise ValueError(
            f"Second-order timestamps ({matched_seconds}) do not match repeat customers"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(OUTPUT_PATH, index=False)
    save_heatmap(cohort, last_full, observation_end)

    overall_customers = int(customers["customer_unique_id"].nunique())
    overall_repeat = int(customers["repeat_customer"].sum())
    overall_rate = overall_repeat / overall_customers
    print(
        f"Customers: {overall_customers:,}    "
        f"with more than one delivered order: {overall_repeat:,}    "
        f"repeat purchase rate: {overall_rate:.2%}"
    )
    print(
        f"Observation end: {observation_end}    "
        f"last fully observed retention month: {last_full}"
    )
    print()
    print_ranking(cohort, 90)
    print_ranking(cohort, 180)
    print(f"Wrote {OUTPUT_PATH}")
    print(f"Wrote {CHART_PATH}")


if __name__ == "__main__":
    main()
