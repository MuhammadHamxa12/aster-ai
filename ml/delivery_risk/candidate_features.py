from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import FEATURE_COLUMNS

EXTRA_FEATURES = ("seller_count", "max_item_price_brl", "max_item_freight_brl")
CANDIDATE_FEATURES = (*FEATURE_COLUMNS, *EXTRA_FEATURES)


def aggregate_items(path: Path) -> pd.DataFrame:
    items = pd.read_csv(path, usecols=["order_id", "seller_id", "price", "freight_value"])
    if items.isna().any().any():
        raise ValueError("Candidate features require complete item, seller, price and freight data.")
    return items.groupby("order_id", sort=False).agg(
        item_count=("seller_id", "size"),
        items_total_brl=("price", "sum"),
        freight_total_brl=("freight_value", "sum"),
        seller_count=("seller_id", "nunique"),
        max_item_price_brl=("price", "max"),
        max_item_freight_brl=("freight_value", "max"),
    )


def aligned_features(orders: pd.DataFrame, items: pd.DataFrame) -> np.ndarray:
    aligned = items.reindex(orders["order_id"])
    if aligned.isna().any().any():
        raise ValueError("Every prepared order must have item and seller records.")
    for column in ("item_count", "items_total_brl", "freight_total_brl"):
        if not np.allclose(aligned[column], orders[column], rtol=0, atol=1e-6):
            raise ValueError(f"Raw items disagree with prepared orders for {column}.")
    return aligned[list(EXTRA_FEATURES)].to_numpy()
