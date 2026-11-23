"""Load Olist CSVs, validate them, and save reusable delivered-order datasets.

Grain of the outputs:
- orders_enriched.csv is one row per delivered order. Payment value is summed
  to the order before the join so multiple payment rows cannot duplicate orders.
- order_items_enriched.csv is one row per delivered order item. Category names
  are the English translation, with missing categories filled as 'unknown'.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed"
OUTPUTS = ROOT / "outputs"

SOURCE_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "categories": "product_category_name_translation.csv",
}


def load_sources():
    frames = {}
    for name, filename in SOURCE_FILES.items():
        path = ROOT / filename
        frames[name] = pd.read_csv(path)
    return frames


def validation_frame(frames):
    rows = []
    for name, df in frames.items():
        rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": df.shape[1],
                "missing_cells": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
            }
        )
    return pd.DataFrame(rows)


def missing_by_column(frames):
    rows = []
    for name, df in frames.items():
        missing = df.isna().sum()
        for column, count in missing.items():
            if count:
                rows.append(
                    {
                        "dataset": name,
                        "column": column,
                        "missing": int(count),
                        "missing_pct": round(100 * count / len(df), 4),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["dataset", "column", "missing", "missing_pct"])
    return pd.DataFrame(rows).sort_values(["dataset", "missing"], ascending=[True, False])


def assert_unique(df, columns, label):
    dupes = int(df.duplicated(columns).sum())
    if dupes:
        raise ValueError(f"{label} has {dupes} duplicate rows on {columns}")


def build_orders_enriched(orders, customers, payments):
    assert_unique(orders, ["order_id"], "orders")
    assert_unique(customers, ["customer_id"], "customers")

    delivered = orders.loc[orders["order_status"] == "delivered"].copy()
    delivered["order_purchase_timestamp"] = pd.to_datetime(
        delivered["order_purchase_timestamp"]
    )
    delivered["order_month"] = delivered["order_purchase_timestamp"].dt.strftime("%Y-%m")

    payment_totals = (
        payments.groupby("order_id", as_index=False)["payment_value"]
        .sum()
        .rename(columns={"payment_value": "payment_value"})
    )
    assert_unique(payment_totals, ["order_id"], "payment totals")

    customers_keep = customers[
        ["customer_id", "customer_unique_id", "customer_state"]
    ]

    enriched = delivered.merge(customers_keep, on="customer_id", how="left", validate="many_to_one")
    enriched = enriched.merge(payment_totals, on="order_id", how="left", validate="one_to_one")

    if len(enriched) != len(delivered):
        raise ValueError(
            f"orders_enriched row count {len(enriched)} != delivered orders {len(delivered)}"
        )
    assert_unique(enriched, ["order_id"], "orders_enriched")

    columns = [
        "order_id",
        "customer_id",
        "customer_unique_id",
        "customer_state",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "order_month",
        "payment_value",
    ]
    return enriched[columns]


def build_items_enriched(items, orders_enriched, products, categories):
    assert_unique(items, ["order_id", "order_item_id"], "order items")
    assert_unique(products, ["product_id"], "products")
    assert_unique(categories, ["product_category_name"], "category translation")

    delivered_orders = orders_enriched[
        ["order_id", "customer_unique_id", "customer_state", "order_month"]
    ]
    delivered_items = items.merge(
        delivered_orders, on="order_id", how="inner", validate="many_to_one"
    )

    products_keep = products[["product_id", "product_category_name"]]
    enriched = delivered_items.merge(
        products_keep, on="product_id", how="left", validate="many_to_one"
    )
    enriched = enriched.merge(
        categories, on="product_category_name", how="left", validate="many_to_one"
    )

    if len(enriched) != len(delivered_items):
        raise ValueError(
            "order_items_enriched grew during product/category joins: "
            f"{len(delivered_items)} -> {len(enriched)}"
        )
    assert_unique(enriched, ["order_id", "order_item_id"], "order_items_enriched")

    enriched["product_category_name_english"] = (
        enriched["product_category_name_english"].fillna("unknown")
    )

    columns = [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "customer_unique_id",
        "customer_state",
        "order_month",
        "price",
        "freight_value",
        "product_category_name_english",
    ]
    return enriched[columns]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    frames = load_sources()
    source_summary = validation_frame(frames)
    missing = missing_by_column(frames)

    orders_enriched = build_orders_enriched(
        frames["orders"], frames["customers"], frames["payments"]
    )
    items_enriched = build_items_enriched(
        frames["items"], orders_enriched, frames["products"], frames["categories"]
    )

    orders_path = PROCESSED / "orders_enriched.csv"
    items_path = PROCESSED / "order_items_enriched.csv"
    orders_enriched.to_csv(orders_path, index=False)
    items_enriched.to_csv(items_path, index=False)

    delivered_orders = int((frames["orders"]["order_status"] == "delivered").sum())
    delivered_item_orders = frames["items"].merge(
        frames["orders"].loc[frames["orders"]["order_status"] == "delivered", ["order_id"]],
        on="order_id",
        how="inner",
    )

    revenue = pd.DataFrame(
        [
            {
                "dataset": "orders_enriched",
                "rows": len(orders_enriched),
                "unique_keys": orders_enriched["order_id"].nunique(),
                "duplicate_keys": int(orders_enriched["order_id"].duplicated().sum()),
                "expected_rows": delivered_orders,
                "missing_customer_unique_id": int(orders_enriched["customer_unique_id"].isna().sum()),
                "missing_payment_value": int(orders_enriched["payment_value"].isna().sum()),
                "total_payment_value": round(float(orders_enriched["payment_value"].sum()), 2),
                "total_item_price": None,
                "total_freight_value": None,
            },
            {
                "dataset": "order_items_enriched",
                "rows": len(items_enriched),
                "unique_keys": items_enriched.groupby(["order_id", "order_item_id"]).ngroups,
                "duplicate_keys": int(
                    items_enriched.duplicated(["order_id", "order_item_id"]).sum()
                ),
                "expected_rows": len(delivered_item_orders),
                "missing_customer_unique_id": int(items_enriched["customer_unique_id"].isna().sum()),
                "missing_payment_value": None,
                "total_payment_value": None,
                "total_item_price": round(float(items_enriched["price"].sum()), 2),
                "total_freight_value": round(float(items_enriched["freight_value"].sum()), 2),
            },
        ]
    )

    source_summary.to_csv(OUTPUTS / "01_source_validation.csv", index=False)
    missing.to_csv(OUTPUTS / "01_missing_values.csv", index=False)
    revenue.to_csv(OUTPUTS / "01_revenue_summary.csv", index=False)

    print("Source row counts and missing cells")
    print(source_summary.to_string(index=False))
    print()
    print("Columns with missing values")
    print(missing.to_string(index=False) if len(missing) else "None")
    print()
    print("Prepared datasets")
    print(revenue.to_string(index=False))
    print()
    print(f"Wrote {orders_path}")
    print(f"Wrote {items_path}")
    print(
        "orders_enriched payment revenue: "
        f"{orders_enriched['payment_value'].sum():,.2f} "
        f"across {len(orders_enriched):,} orders "
        f"(duplicate order_id rows: {int(orders_enriched['order_id'].duplicated().sum())})"
    )
    print(
        "order_items_enriched item revenue (price): "
        f"{items_enriched['price'].sum():,.2f}; "
        f"freight: {items_enriched['freight_value'].sum():,.2f}; "
        f"rows: {len(items_enriched):,} "
        f"(duplicate order_id+order_item_id: "
        f"{int(items_enriched.duplicated(['order_id', 'order_item_id']).sum())})"
    )
    unknown = int((items_enriched["product_category_name_english"] == "unknown").sum())
    print(f"order items with category 'unknown': {unknown:,}")


if __name__ == "__main__":
    main()
