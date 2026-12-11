from pathlib import Path

import pandas as pd

ROUTE_FEATURES = (
    "seller_state_count",
    "out_of_state_item_share",
    "same_city_item_share",
    "same_postal_prefix_item_share",
)


def build_route_features(
    data_dir: Path, items_path: Path, order_ids: pd.Series
) -> pd.DataFrame:
    orders = pd.read_csv(
        data_dir / "olist_orders_dataset.csv", usecols=["order_id", "customer_id"]
    )
    customers = pd.read_csv(
        data_dir / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_state", "customer_city", "customer_zip_code_prefix"],
        dtype={"customer_zip_code_prefix": "string"},
    )
    sellers = pd.read_csv(
        data_dir / "olist_sellers_dataset.csv",
        usecols=["seller_id", "seller_state", "seller_city", "seller_zip_code_prefix"],
        dtype={"seller_zip_code_prefix": "string"},
    )
    items = pd.read_csv(items_path, usecols=["order_id", "seller_id"])
    routes = (
        items.loc[items["order_id"].isin(order_ids)]
        .merge(orders, on="order_id", how="left", validate="many_to_one")
        .merge(customers, on="customer_id", how="left", validate="many_to_one")
        .merge(sellers, on="seller_id", how="left", validate="many_to_one")
    )
    if routes.isna().any().any():
        raise ValueError("Route features require seller and customer locations for every item.")

    same_state = routes["seller_state"] == routes["customer_state"]
    routes["out_of_state"] = ~same_state
    routes["same_city"] = same_state & (
        routes["seller_city"].str.strip().str.casefold()
        == routes["customer_city"].str.strip().str.casefold()
    )
    routes["same_postal_prefix"] = (
        routes["seller_zip_code_prefix"].str.zfill(5)
        == routes["customer_zip_code_prefix"].str.zfill(5)
    )
    result = routes.groupby("order_id", sort=False).agg(
        seller_state_count=("seller_state", "nunique"),
        out_of_state_item_share=("out_of_state", "mean"),
        same_city_item_share=("same_city", "mean"),
        same_postal_prefix_item_share=("same_postal_prefix", "mean"),
    )
    aligned = result.reindex(order_ids)
    if aligned.isna().any().any():
        raise ValueError("At least one prepared order has no route features.")
    return aligned
