"""Unit and smoke tests for BigMart Sales Intelligence pipeline and Streamlit app."""

from __future__ import annotations

import os
import pickle
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import (
    FEATURE_COLUMNS,
    fit_imputation_stats,
    map_encoded_feature_to_base,
    transform_features,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_df = pd.DataFrame(
            [
                {
                    "Item_Identifier": "FDA15",
                    "Item_Weight": 9.3,
                    "Item_Fat_Content": "LF",
                    "Item_Visibility": 0.0,
                    "Item_Type": "Dairy",
                    "Item_MRP": 249.8,
                    "Outlet_Identifier": "OUT049",
                    "Outlet_Establishment_Year": 1999,
                    "Outlet_Size": "Medium",
                    "Outlet_Location_Type": "Tier 1",
                    "Outlet_Type": "Supermarket Type1",
                },
                {
                    "Item_Identifier": "NCD19",
                    "Item_Weight": np.nan,
                    "Item_Fat_Content": "low fat",
                    "Item_Visibility": 0.05,
                    "Item_Type": "Household",
                    "Item_MRP": 53.8,
                    "Outlet_Identifier": "OUT010",
                    "Outlet_Establishment_Year": 1998,
                    "Outlet_Size": np.nan,
                    "Outlet_Location_Type": "Tier 3",
                    "Outlet_Type": "Grocery Store",
                },
            ]
        )

    def test_fit_and_transform_no_nulls_and_alignment(self) -> None:
        stats = fit_imputation_stats(self.sample_df)
        X = transform_features(self.sample_df, stats)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertFalse(X.isna().any().any())
        self.assertEqual(X.loc[0, "Item_Fat_Content"], "Low Fat")
        self.assertEqual(X.loc[1, "Item_Fat_Content"], "Non-Edible")
        self.assertEqual(int(X.loc[0, "Has_Visibility"]), 0)
        self.assertGreater(float(X.loc[0, "Item_Visibility_Clean"]), 0.0)

    def test_single_row_matches_batch_schema(self) -> None:
        stats = fit_imputation_stats(self.sample_df)
        single = pd.DataFrame(
            [
                {
                    "Item_Category": "DR",
                    "Item_Fat_Content": "Regular",
                    "Item_Type": "Soft Drinks",
                    "Item_MRP": 120.0,
                    "Item_Weight": 10.5,
                    "Item_Visibility": 0.04,
                    "Outlet_Identifier": "OUT027",
                    "Outlet_Type": "Supermarket Type3",
                    "Outlet_Size": "Medium",
                    "Outlet_Location_Type": "Tier 3",
                    "Outlet_Age": 28,
                }
            ]
        )
        X_single = transform_features(single, stats)
        self.assertEqual(list(X_single.columns), FEATURE_COLUMNS)
        self.assertEqual(X_single.loc[0, "Item_Category"], "DR")

    def test_encoded_feature_mapping(self) -> None:
        self.assertEqual(map_encoded_feature_to_base("num__Item_MRP"), "Item_MRP")
        self.assertEqual(
            map_encoded_feature_to_base("cat__Outlet_Type_Supermarket Type3"),
            "Outlet_Type",
        )
        self.assertEqual(
            map_encoded_feature_to_base("cat__Outlet_Identifier_OUT027"),
            "Outlet_Identifier",
        )

    def test_saved_models_and_calibrated_intervals(self) -> None:
        with open(MODELS_DIR / "best_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(MODELS_DIR / "quantile_low.pkl", "rb") as f:
            q_low = pickle.load(f)
        with open(MODELS_DIR / "quantile_high.pkl", "rb") as f:
            q_high = pickle.load(f)
        with open(MODELS_DIR / "pipeline_meta.pkl", "rb") as f:
            meta = pickle.load(f)
        with open(MODELS_DIR / "metrics.pkl", "rb") as f:
            metrics = pickle.load(f)

        df_head = pd.read_csv(DATA_DIR / "Train.csv", nrows=20)
        X = transform_features(df_head, meta["stats"])
        preds = np.clip(model.predict(X), 0.0, None)
        delta = metrics["conformal"]["conformal_delta"]
        lows = np.minimum(np.clip(q_low.predict(X) - delta, 0.0, None), preds)
        highs = np.maximum(np.maximum(lows, q_high.predict(X) + delta), preds)

        self.assertTrue(np.all(preds >= 0.0))
        self.assertTrue(np.all(lows <= preds))
        self.assertTrue(np.all(preds <= highs))
        self.assertGreaterEqual(metrics["conformal"]["calibrated_coverage"], 0.89)
        self.assertGreater(metrics["aggregate"]["store_accuracy_pct"], 90.0)

    def test_streamlit_app_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        prev_cwd = os.getcwd()
        try:
            os.chdir(ROOT_DIR)
            at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=30)
            at.run()
            self.assertEqual(len(at.exception), 0)
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0)
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
