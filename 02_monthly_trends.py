"""Monthly revenue and order trends for delivered Olist items.

Source: processed/order_items_enriched.csv (one row per delivered order item).
Item revenue is the sum of price. Freight is the sum of freight_value.
GMV is price + freight, kept separate so freight is not mixed into item revenue.
Order counts are distinct order_id values. An order sits in one state, so state
order counts add up to the overall total. An order can contain several
categories, so category order counts can overlap.

Incomplete boundary months are flagged from the purchase calendar, not from a
hard-coded list. The public orders file starts mid-September 2016 and ends
mid-October 2018. Months in that span with a short purchase window, a gap, or
no delivered orders (September and October 2018 are purchased but not
delivered) are marked incomplete. Month-over-month rates that use one of those
months are saved, and mom_comparable is False so they are not read as demand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed"
OUTPUTS = ROOT / "outputs"
CHARTS = ROOT / "charts"

ITEMS_PATH = PROCESSED / "order_items_enriched.csv"
ORDERS_PATH = PROCESSED / "orders_enriched.csv"
RAW_ORDERS_PATH = ROOT / "olist_orders_dataset.csv"

TOP_STATES = 5
TOP_CATEGORIES = 8
PARTIAL_ACTIVE_DAYS = 20

METRIC_COLS = ["item_revenue", "freight", "gmv", "orders"]
MOM_COLS = [f"{col}_mom" for col in METRIC_COLS]

STATE_COLORS = {
    "SP": "#1f4e79",
    "RJ": "#c45911",
    "MG": "#548235",
    "RS": "#7030a0",
    "PR": "#2e75b6",
    "Other": "#7f7f7f",
}
CATEGORY_COLORS = [
    "#1f4e79",
    "#c45911",
    "#548235",
    "#7030a0",
    "#2e75b6",
    "#bf8f00",
    "#833c0c",
    "#20606e",
    "#7f7f7f",
]


def load_items():
    items = pd.read_csv(ITEMS_PATH)
    required = {
        "order_id",
        "customer_state",
        "order_month",
        "price",
        "freight_value",
        "product_category_name_english",
    }
    missing = required - set(items.columns)
    if missing:
        raise ValueError(f"order_items_enriched.csv is missing columns: {sorted(missing)}")
    items["order_month"] = items["order_month"].astype(str)
    return items


def load_purchase_calendar():
    delivered = pd.read_csv(ORDERS_PATH, parse_dates=["order_purchase_timestamp"])
    delivered["purchase_day"] = delivered["order_purchase_timestamp"].dt.floor("D")
    raw = pd.read_csv(
        RAW_ORDERS_PATH,
        usecols=["order_id", "order_purchase_timestamp"],
        parse_dates=["order_purchase_timestamp"],
    )
    return delivered, raw


def month_index(start, end):
    periods = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
    return [period.strftime("%Y-%m") for period in periods]


def build_month_flags(delivered, raw):
    """Flag months that do not represent a full delivered operating month."""
    raw_min = raw["order_purchase_timestamp"].min()
    raw_max = raw["order_purchase_timestamp"].max()
    months = month_index(raw_min, raw_max)

    raw = raw.copy()
    raw["order_month"] = raw["order_purchase_timestamp"].dt.strftime("%Y-%m")
    raw_counts = raw.groupby("order_month")["order_id"].nunique()

    delivered = delivered.copy()
    delivered["order_month"] = delivered["order_purchase_timestamp"].dt.strftime("%Y-%m")
    delivered_stats = delivered.groupby("order_month").agg(
        delivered_orders=("order_id", "nunique"),
        first_purchase=("order_purchase_timestamp", "min"),
        last_purchase=("order_purchase_timestamp", "max"),
        active_days=("purchase_day", "nunique"),
    )

    rows = []
    start_month = raw_min.strftime("%Y-%m")
    end_month = raw_max.strftime("%Y-%m")
    for month in months:
        stats = delivered_stats.loc[month] if month in delivered_stats.index else None
        raw_orders = int(raw_counts.get(month, 0))
        delivered_orders = int(stats["delivered_orders"]) if stats is not None else 0
        active_days = int(stats["active_days"]) if stats is not None else 0
        first_purchase = stats["first_purchase"] if stats is not None else pd.NaT
        last_purchase = stats["last_purchase"] if stats is not None else pd.NaT

        reasons = []
        if month == start_month and raw_min.day > 1:
            reasons.append("dataset_start")
        if month == end_month and raw_max.day < raw_max.days_in_month:
            reasons.append("dataset_end")
        if raw_orders == 0:
            reasons.append("no_orders_in_source")
        elif delivered_orders == 0:
            reasons.append("no_delivered_orders")
        elif active_days < PARTIAL_ACTIVE_DAYS:
            reasons.append("partial_purchase_window")

        rows.append(
            {
                "order_month": month,
                "raw_orders": raw_orders,
                "delivered_orders": delivered_orders,
                "active_days": active_days,
                "first_purchase": first_purchase,
                "last_purchase": last_purchase,
                "incomplete_boundary": bool(reasons),
                "boundary_reason": ";".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def aggregate(items, group_col=None):
    keys = ["order_month"] if group_col is None else [group_col, "order_month"]
    out = items.groupby(keys, as_index=False).agg(
        item_revenue=("price", "sum"),
        freight=("freight_value", "sum"),
        orders=("order_id", "nunique"),
    )
    out["gmv"] = out["item_revenue"] + out["freight"]
    return out


def complete_grid(frame, group_col, groups, months):
    if group_col is None:
        out = frame.set_index("order_month").reindex(months)
        for col in METRIC_COLS:
            out[col] = out[col].fillna(0)
        return out.reset_index().rename(columns={"index": "order_month"})

    index = pd.MultiIndex.from_product([groups, months], names=[group_col, "order_month"])
    out = frame.set_index([group_col, "order_month"]).reindex(index)
    for col in METRIC_COLS:
        out[col] = out[col].fillna(0)
    return out.reset_index()


def add_growth(frame, group_col, flags):
    sort_cols = ["order_month"] if group_col is None else [group_col, "order_month"]
    out = frame.sort_values(sort_cols).copy()
    out = out.merge(
        flags[["order_month", "incomplete_boundary", "boundary_reason"]],
        on="order_month",
        how="left",
    )
    grouped = out.groupby(group_col, sort=False) if group_col else [(None, out)]
    pieces = []
    for _, part in grouped:
        part = part.copy()
        for col in METRIC_COLS:
            part[f"{col}_mom"] = part[col].pct_change().replace([np.inf, -np.inf], np.nan)
        prior_incomplete = part["incomplete_boundary"].shift(1)
        part["mom_comparable"] = (prior_incomplete == False) & (part["incomplete_boundary"] == False)
        pieces.append(part)
    out = pd.concat(pieces, ignore_index=True) if group_col else pieces[0]
    for col in ["item_revenue", "freight", "gmv"]:
        out[col] = out[col].round(2)
    out["orders"] = out["orders"].astype(int)
    for col in MOM_COLS:
        out[col] = out[col].round(6)
    return out


def rank_groups(items, column, top_n):
    ranking = (
        items.groupby(column, as_index=False)
        .agg(item_revenue=("price", "sum"), freight=("freight_value", "sum"), orders=("order_id", "nunique"))
        .sort_values("item_revenue", ascending=False)
    )
    ranking["gmv"] = ranking["item_revenue"] + ranking["freight"]
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["group"] = np.where(ranking["rank"] <= top_n, ranking[column], "Other")
    keep = ranking.loc[ranking["rank"] <= top_n, column].tolist()
    return ranking, keep + ["Other"]


def assign_group(items, column, keep_values, group_col):
    out = items.copy()
    out[group_col] = np.where(out[column].isin(keep_values), out[column], "Other")
    return out


def assert_partition(overall, by_group, group_col, label):
    summed = by_group.groupby("order_month", as_index=False)[METRIC_COLS].sum()
    merged = overall[["order_month", *METRIC_COLS]].merge(
        summed, on="order_month", suffixes=("_overall", "_group")
    )
    for col in ["item_revenue", "freight", "gmv"]:
        gap = (merged[f"{col}_overall"] - merged[f"{col}_group"]).abs().max()
        if gap > 0.05:
            raise ValueError(f"{label} {col} does not add back to the overall total (max gap {gap})")
    if group_col == "customer_state":
        order_gap = (merged["orders_overall"] - merged["orders_group"]).abs().max()
        if order_gap != 0:
            raise ValueError(f"State order counts do not add back to overall orders (max gap {order_gap})")


def month_timestamp(month):
    return pd.Timestamp(f"{month}-01")


def shade_incomplete(fig, flags, row=None, col=None):
    for month in flags.loc[flags["incomplete_boundary"], "order_month"]:
        start = month_timestamp(month) - pd.Timedelta(days=14)
        end = month_timestamp(month) + pd.Timedelta(days=16)
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor="rgba(120, 120, 120, 0.16)",
            line_width=0,
            row=row,
            col=col,
        )


def style_figure(fig, y_title, y2_title=None):
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=640,
        legend_title_text="",
        hovermode="x unified",
        margin=dict(t=90, r=40, b=60, l=70),
    )
    fig.update_xaxes(title_text="Purchase month", tickformat="%Y-%m", dtick="M1")
    fig.update_yaxes(title_text=y_title)
    if y2_title:
        fig.update_yaxes(title_text=y2_title, secondary_y=True)


def write_chart(fig, name):
    path = CHARTS / name
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path


def chart_overall(overall, flags):
    plot = overall.copy()
    plot["month"] = plot["order_month"].map(month_timestamp)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=plot["month"], y=plot["item_revenue"], name="Item revenue (price)", marker_color="#1f4e79"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=plot["month"], y=plot["freight"], name="Freight", marker_color="#9dc3e6"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=plot["month"],
            y=plot["orders"],
            name="Distinct orders",
            mode="lines+markers",
            line=dict(color="#c45911", width=2),
        ),
        secondary_y=True,
    )
    shade_incomplete(fig, flags)
    fig.update_layout(
        barmode="stack",
        title="Monthly item revenue, freight, and distinct orders<br><sup>Delivered orders. Stacked bars are GMV (price + freight), BRL. Shaded months are incomplete boundaries.</sup>",
    )
    style_figure(fig, "BRL", "Distinct orders")
    return write_chart(fig, "02_monthly_overall.html")


def chart_groups(frame, group_col, colors, title, filename, flags):
    groups = list(dict.fromkeys(frame[group_col]))
    plot = frame.copy()
    plot["month"] = plot["order_month"].map(month_timestamp)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Item revenue (price, BRL)", "Distinct orders"),
        vertical_spacing=0.12,
    )
    for i, group in enumerate(groups):
        part = plot.loc[plot[group_col] == group]
        color = colors[group] if isinstance(colors, dict) else colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=part["month"],
                y=part["item_revenue"],
                name=group,
                mode="lines",
                legendgroup=group,
                line=dict(color=color, width=2),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=part["month"],
                y=part["orders"],
                name=group,
                mode="lines",
                legendgroup=group,
                showlegend=False,
                line=dict(color=color, width=2),
            ),
            row=2,
            col=1,
        )
    shade_incomplete(fig, flags, row=1, col=1)
    shade_incomplete(fig, flags, row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=780,
        title=title,
        hovermode="x unified",
        legend_title_text="",
        margin=dict(t=90, r=40, b=50, l=70),
    )
    fig.update_xaxes(title_text="Purchase month", tickformat="%Y-%m", dtick="M1", row=2, col=1)
    fig.update_yaxes(title_text="Item revenue (BRL)", row=1, col=1)
    fig.update_yaxes(title_text="Distinct orders", row=2, col=1)
    return write_chart(fig, filename)


def chart_mom(overall, flags):
    plot = overall.copy()
    plot.loc[~plot["mom_comparable"], MOM_COLS] = np.nan
    plot["month"] = plot["order_month"].map(month_timestamp)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot["month"],
            y=plot["gmv_mom"],
            name="GMV MoM",
            mode="lines+markers",
            line=dict(color="#1f4e79", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot["month"],
            y=plot["orders_mom"],
            name="Orders MoM",
            mode="lines+markers",
            line=dict(color="#c45911", width=2),
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#b0b0b0")
    shade_incomplete(fig, flags)
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=560,
        title="Month-over-month growth, complete months only<br><sup>Comparable pairs only. Shaded months are incomplete and are omitted from the lines. Rates are (this month − prior month) / prior month.</sup>",
        hovermode="x unified",
        yaxis_tickformat=".0%",
        yaxis_title="Month-over-month growth",
        xaxis_title="Purchase month",
        xaxis_tickformat="%Y-%m",
        xaxis_dtick="M1",
        margin=dict(t=90, r=40, b=60, l=70),
    )
    return write_chart(fig, "02_monthly_mom.html")


def print_summary(overall, state_rank, category_rank, flags):
    complete = overall.loc[~overall["incomplete_boundary"]].copy()
    comparable = overall.loc[overall["mom_comparable"]].copy()
    peak_gmv = complete.loc[complete["gmv"].idxmax()]
    peak_orders = complete.loc[complete["orders"].idxmax()]
    flagged = flags.loc[flags["incomplete_boundary"], ["order_month", "boundary_reason", "raw_orders", "delivered_orders", "active_days"]]

    print("Incomplete boundary months")
    print(flagged.to_string(index=False))
    print()
    print("Overall monthly metrics (all months in the source span)")
    show = overall[
        ["order_month", "item_revenue", "freight", "gmv", "orders", "gmv_mom", "orders_mom", "incomplete_boundary", "mom_comparable"]
    ]
    print(show.to_string(index=False))
    print()
    print(
        f"Complete-month peak GMV: {peak_gmv['order_month']} "
        f"GMV {peak_gmv['gmv']:,.2f} (item revenue {peak_gmv['item_revenue']:,.2f}, "
        f"freight {peak_gmv['freight']:,.2f}, orders {int(peak_orders['orders']):,} in {peak_orders['order_month']})"
    )
    print(
        "Comparable-month median MoM: "
        f"GMV {comparable['gmv_mom'].median():.1%}, orders {comparable['orders_mom'].median():.1%} "
        f"over {len(comparable)} months"
    )
    print()
    print("Top states by item revenue (price); remaining states roll into Other")
    print(
        state_rank.loc[state_rank["rank"] <= TOP_STATES, ["customer_state", "item_revenue", "gmv", "orders"]]
        .to_string(index=False)
    )
    print()
    print("Top categories by item revenue (price); remaining categories roll into Other")
    print(
        category_rank.loc[
            category_rank["rank"] <= TOP_CATEGORIES,
            ["product_category_name_english", "item_revenue", "gmv", "orders"],
        ].to_string(index=False)
    )


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    items = load_items()
    delivered, raw = load_purchase_calendar()
    flags = build_month_flags(delivered, raw)
    months = flags["order_month"].tolist()

    state_rank, state_groups = rank_groups(items, "customer_state", TOP_STATES)
    category_rank, category_groups = rank_groups(items, "product_category_name_english", TOP_CATEGORIES)
    top_states = state_groups[:-1]
    top_categories = category_groups[:-1]

    items = assign_group(items, "customer_state", top_states, "customer_state")
    # assign_group overwrites customer_state. Rank table already holds the original names.
    items = assign_group(items, "product_category_name_english", top_categories, "product_category_name_english")

    overall = add_growth(
        complete_grid(aggregate(items), None, None, months),
        None,
        flags,
    )
    by_state = add_growth(
        complete_grid(aggregate(items, "customer_state"), "customer_state", state_groups, months),
        "customer_state",
        flags,
    )
    by_category = add_growth(
        complete_grid(
            aggregate(items, "product_category_name_english"),
            "product_category_name_english",
            category_groups,
            months,
        ),
        "product_category_name_english",
        flags,
    )

    by_state["customer_state"] = pd.Categorical(by_state["customer_state"], state_groups, ordered=True)
    by_category["product_category_name_english"] = pd.Categorical(
        by_category["product_category_name_english"], category_groups, ordered=True
    )
    by_state = by_state.sort_values(["customer_state", "order_month"])
    by_category = by_category.sort_values(["product_category_name_english", "order_month"])

    assert_partition(overall, by_state, "customer_state", "state")
    assert_partition(overall, by_category, "product_category_name_english", "category")

    state_rank = state_rank.round({"item_revenue": 2, "freight": 2, "gmv": 2})
    category_rank = category_rank.round({"item_revenue": 2, "freight": 2, "gmv": 2})

    overall.to_csv(OUTPUTS / "02_monthly_overall.csv", index=False)
    by_state.to_csv(OUTPUTS / "02_monthly_by_state.csv", index=False)
    by_category.to_csv(OUTPUTS / "02_monthly_by_category.csv", index=False)
    flags.to_csv(OUTPUTS / "02_month_flags.csv", index=False)
    state_rank.to_csv(OUTPUTS / "02_state_groups.csv", index=False)
    category_rank.to_csv(OUTPUTS / "02_category_groups.csv", index=False)

    category_colors = {
        group: CATEGORY_COLORS[i] for i, group in enumerate(category_groups)
    }
    paths = [
        chart_overall(overall, flags),
        chart_groups(
            by_state,
            "customer_state",
            STATE_COLORS,
            "Monthly item revenue and orders by state<br><sup>Top 5 states by item revenue (price). All other states are Other. Shaded months are incomplete boundaries.</sup>",
            "02_monthly_by_state.html",
            flags,
        ),
        chart_groups(
            by_category,
            "product_category_name_english",
            category_colors,
            "Monthly item revenue and orders by category<br><sup>Top 8 categories by item revenue (price). All other categories are Other. Shaded months are incomplete boundaries.</sup>",
            "02_monthly_by_category.html",
            flags,
        ),
        chart_mom(overall, flags),
    ]

    print_summary(overall, state_rank, category_rank, flags)
    print()
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
