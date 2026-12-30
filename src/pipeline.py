"""Shared feature engineering, preprocessing, and explainability pipeline for BigMart Sales Intelligence."""

from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_YEAR = 2013

MRP_BINS = [0, 69, 136, 203, 300]
MRP_LABELS = [
    "Budget (<₹69)",
    "MidRange (₹69–136)",
    "Upper-Mid (₹136–203)",
    "Premium (₹203+)",
]

AGE_BINS = [0, 5, 10, 30]
AGE_LABELS = ["New", "Mature", "Established"]

NUMERIC_FEATURES = [
    "Item_Weight",
    "Item_Visibility_Clean",
    "Item_MRP",
    "Outlet_Age",
    "Has_Visibility",
]

CATEGORICAL_FEATURES = [
    "Item_Fat_Content",
    "Item_Category",
    "Item_Type",
    "MRP_Cluster",
    "Outlet_Identifier",
    "Outlet_Type",
    "Outlet_Size",
    "Outlet_Location_Type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CATEGORY_LABELS = {
    "FD": "Food (FD)",
    "DR": "Drinks (DR)",
    "NC": "Non-Consumable (NC)",
}

OUTLET_PROFILES = {
    "OUT010": {
        "Outlet_Type": "Grocery Store",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 3",
        "Outlet_Establishment_Year": 1998,
    },
    "OUT013": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "High",
        "Outlet_Location_Type": "Tier 3",
        "Outlet_Establishment_Year": 1987,
    },
    "OUT017": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 2",
        "Outlet_Establishment_Year": 2007,
    },
    "OUT018": {
        "Outlet_Type": "Supermarket Type2",
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 3",
        "Outlet_Establishment_Year": 2009,
    },
    "OUT019": {
        "Outlet_Type": "Grocery Store",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Establishment_Year": 1985,
    },
    "OUT027": {
        "Outlet_Type": "Supermarket Type3",
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 3",
        "Outlet_Establishment_Year": 1985,
    },
    "OUT035": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 2",
        "Outlet_Establishment_Year": 2004,
    },
    "OUT045": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 2",
        "Outlet_Establishment_Year": 2002,
    },
    "OUT046": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "Small",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Establishment_Year": 1997,
    },
    "OUT049": {
        "Outlet_Type": "Supermarket Type1",
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Establishment_Year": 1999,
    },
}


def standardize_fat_content(series: pd.Series) -> pd.Series:
    """Normalize inconsistent Item_Fat_Content labels."""
    return series.astype(str).replace({
        "low fat": "Low Fat",
        "LF": "Low Fat",
        "reg": "Regular",
    })


def fit_imputation_stats(df_train: pd.DataFrame) -> dict:
    """Compute leak-free imputation statistics strictly from training rows."""
    df = df_train.copy()
    df["Item_Fat_Content"] = standardize_fat_content(df["Item_Fat_Content"])

    item_weight_by_id = (
        df.groupby("Item_Identifier")["Item_Weight"].mean().dropna().to_dict()
        if "Item_Identifier" in df.columns
        else {}
    )
    global_weight_median = float(df["Item_Weight"].median())

    outlet_size_by_type = {}
    if "Outlet_Type" in df.columns and "Outlet_Size" in df.columns:
        for otype, grp in df.groupby("Outlet_Type"):
            modes = grp["Outlet_Size"].dropna().mode()
            if len(modes) > 0:
                outlet_size_by_type[otype] = str(modes.iloc[0])
    global_outlet_size_mode = (
        str(df["Outlet_Size"].dropna().mode().iloc[0])
        if df["Outlet_Size"].dropna().shape[0] > 0
        else "Medium"
    )

    nonzero_vis = df.loc[df["Item_Visibility"] > 0]
    item_vis_nonzero_by_id = (
        nonzero_vis.groupby("Item_Identifier")["Item_Visibility"].mean().dropna().to_dict()
        if "Item_Identifier" in df.columns
        else {}
    )
    global_vis_nonzero_median = float(nonzero_vis["Item_Visibility"].median())

    return {
        "item_weight_by_id": item_weight_by_id,
        "global_weight_median": global_weight_median,
        "outlet_size_by_type": outlet_size_by_type,
        "global_outlet_size_mode": global_outlet_size_mode,
        "item_vis_nonzero_by_id": item_vis_nonzero_by_id,
        "global_vis_nonzero_median": global_vis_nonzero_median,
    }


def transform_features(df_raw: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Apply deterministic cleaning and feature engineering using pre-fit train stats."""
    df = df_raw.copy()

    # Item Category (FD / DR / NC)
    if "Item_Category" not in df.columns:
        if "Item_Identifier" in df.columns:
            df["Item_Category"] = (
                df["Item_Identifier"].astype(str).str[:2].where(
                    df["Item_Identifier"].astype(str).str[:2].isin(["FD", "DR", "NC"]),
                    "FD",
                )
            )
        else:
            df["Item_Category"] = "FD"
    else:
        df["Item_Category"] = df["Item_Category"].astype(str)

    # Fat Content normalization + Non-Consumable alignment
    df["Item_Fat_Content"] = standardize_fat_content(df["Item_Fat_Content"])
    df.loc[df["Item_Category"] == "NC", "Item_Fat_Content"] = "Non-Edible"

    # Item Weight imputation
    if "Item_Identifier" in df.columns:
        mapped_w = df["Item_Identifier"].map(stats["item_weight_by_id"])
        df["Item_Weight"] = pd.to_numeric(df["Item_Weight"], errors="coerce").fillna(mapped_w)
    else:
        df["Item_Weight"] = pd.to_numeric(df["Item_Weight"], errors="coerce")
    df["Item_Weight"] = df["Item_Weight"].fillna(stats["global_weight_median"])

    # Outlet Age
    if "Outlet_Age" not in df.columns:
        est_year = pd.to_numeric(df["Outlet_Establishment_Year"], errors="coerce").fillna(1999)
        df["Outlet_Age"] = REFERENCE_YEAR - est_year
    else:
        df["Outlet_Age"] = pd.to_numeric(df["Outlet_Age"], errors="coerce").fillna(14)

    # Outlet Size imputation
    mapped_os = df["Outlet_Type"].map(stats["outlet_size_by_type"])
    df["Outlet_Size"] = df["Outlet_Size"].fillna(mapped_os).fillna(stats["global_outlet_size_mode"])

    # Visibility indicator & cleaned visibility ratio
    raw_vis = pd.to_numeric(df["Item_Visibility"], errors="coerce").fillna(0.0)
    df["Has_Visibility"] = (raw_vis > 0).astype(int)

    vis_clean = raw_vis.replace(0.0, np.nan)
    if "Item_Identifier" in df.columns:
        mapped_vis = df["Item_Identifier"].map(stats["item_vis_nonzero_by_id"])
        vis_clean = vis_clean.fillna(mapped_vis)
    else:
        mapped_vis = pd.Series(np.nan, index=df.index)
    vis_clean = vis_clean.fillna(stats["global_vis_nonzero_median"])
    df["Item_Visibility_Clean"] = vis_clean

    # Price engineering & natural 4-tier BigMart MRP clusters
    df["Item_MRP"] = pd.to_numeric(df["Item_MRP"], errors="coerce").fillna(140.0)

    df["MRP_Cluster"] = (
        pd.cut(df["Item_MRP"], bins=MRP_BINS, labels=MRP_LABELS, include_lowest=True)
        .astype(str)
        .replace("nan", MRP_LABELS[-1])
    )

    if "Outlet_Identifier" not in df.columns:
        df["Outlet_Identifier"] = "CUSTOM"

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df[FEATURE_COLUMNS].copy()


def map_encoded_feature_to_base(encoded_name: str) -> str:
    """Map ColumnTransformer output feature names back to original feature names."""
    clean = encoded_name.split("__", 1)[-1]
    if clean in NUMERIC_FEATURES:
        return clean
    for cat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if clean == cat or clean.startswith(f"{cat}_"):
            return cat
    return clean
