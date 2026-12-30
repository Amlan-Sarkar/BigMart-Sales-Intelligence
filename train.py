"""Reproducible training, GroupKFold validation, conformal calibration, and artifact export."""

from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.pipeline import (
    AGE_BINS,
    AGE_LABELS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MRP_BINS,
    MRP_LABELS,
    NUMERIC_FEATURES,
    fit_imputation_stats,
    transform_features,
)

SEED = 42
ROOT_DIR = Path(__file__).parent
DATA_PATH = ROOT_DIR / "data" / "Train.csv"
MODELS_DIR = ROOT_DIR / "models"


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_candidate_models() -> dict:
    return {
        "Ridge Regression": Ridge(alpha=10.0, random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=260,
            max_depth=10,
            min_samples_leaf=12,
            random_state=SEED,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=12,
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=250,
            learning_rate=0.025,
            max_depth=3,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=SEED,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.025,
            max_depth=4,
            num_leaves=15,
            min_child_samples=35,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            verbose=-1,
        ),
        "HistGBR (Poisson)": HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=250,
            max_depth=4,
            learning_rate=0.03,
            min_samples_leaf=30,
            random_state=SEED,
        ),
        "Stacking Ensemble": StackingRegressor(
            estimators=[
                (
                    "xgb",
                    xgb.XGBRegressor(
                        n_estimators=250,
                        learning_rate=0.025,
                        max_depth=3,
                        min_child_weight=20,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
                (
                    "lgb",
                    lgb.LGBMRegressor(
                        n_estimators=250,
                        learning_rate=0.025,
                        max_depth=4,
                        num_leaves=15,
                        min_child_samples=35,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=SEED,
                        verbose=-1,
                    ),
                ),
                (
                    "et",
                    ExtraTreesRegressor(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=12,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
                (
                    "hgb",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        max_iter=250,
                        max_depth=4,
                        learning_rate=0.03,
                        min_samples_leaf=30,
                        random_state=SEED,
                    ),
                ),
            ],
            final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 25)),
            cv=3,
            n_jobs=-1,
        ),
    }


def make_pipeline(estimator):
    from sklearn.pipeline import Pipeline

    return Pipeline([("pre", make_preprocessor()), ("model", clone(estimator))])


def eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    y = df["Item_Outlet_Sales"].values
    groups = df["Item_Identifier"].values

    candidates = build_candidate_models()
    gkf = GroupKFold(n_splits=5)

    grouped_cv_metrics: dict[str, dict] = {}
    oof_predictions: dict[str, np.ndarray] = {
        name: np.zeros(len(df)) for name in candidates
    }

    print("Running 5-fold GroupKFold (grouped by Item_Identifier)...")
    for name, est in candidates.items():
        fold_r2, fold_mae, fold_rmse = [], [], []
        for tr_idx, va_idx in gkf.split(df, y, groups=groups):
            stats = fit_imputation_stats(df.iloc[tr_idx])
            X_tr = transform_features(df.iloc[tr_idx], stats)
            X_va = transform_features(df.iloc[va_idx], stats)

            pipe = make_pipeline(est)
            pipe.fit(X_tr, y[tr_idx])
            pred = np.clip(pipe.predict(X_va), 0.0, None)
            oof_predictions[name][va_idx] = pred

            m = eval_regression(y[va_idx], pred)
            fold_r2.append(m["R2"])
            fold_mae.append(m["MAE"])
            fold_rmse.append(m["RMSE"])

        grouped_cv_metrics[name] = {
            "MAE": float(np.mean(fold_mae)),
            "RMSE": float(np.mean(fold_rmse)),
            "R2": float(np.mean(fold_r2)),
            "MAE_STD": float(np.std(fold_mae)),
            "RMSE_STD": float(np.std(fold_rmse)),
            "R2_STD": float(np.std(fold_r2)),
        }
        print(
            f"  {name:20s} | R2={grouped_cv_metrics[name]['R2']:.4f} | "
            f"RMSE=Rs.{grouped_cv_metrics[name]['RMSE']:.1f} | "
            f"MAE=Rs.{grouped_cv_metrics[name]['MAE']:.1f}"
        )

    best_model_name = max(
        grouped_cv_metrics, key=lambda k: grouped_cv_metrics[k]["R2"]
    )
    print(f"\nSelected best model (by Grouped-CV R2): {best_model_name}")
    best_oof = oof_predictions[best_model_name]

    # Out-of-fold Conformal Quantile Regression (q05 & q95 -> calibrated 90% interval)
    print("Training out-of-fold quantile regressors for conformal 90% intervals...")
    oof_q05 = np.zeros(len(df))
    oof_q95 = np.zeros(len(df))
    q_low_est = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.05,
        max_iter=240,
        max_depth=4,
        learning_rate=0.035,
        min_samples_leaf=30,
        random_state=SEED,
    )
    q_high_est = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.95,
        max_iter=240,
        max_depth=4,
        learning_rate=0.035,
        min_samples_leaf=30,
        random_state=SEED,
    )

    for tr_idx, va_idx in gkf.split(df, y, groups=groups):
        stats = fit_imputation_stats(df.iloc[tr_idx])
        X_tr = transform_features(df.iloc[tr_idx], stats)
        X_va = transform_features(df.iloc[va_idx], stats)

        p_low = make_pipeline(q_low_est)
        p_high = make_pipeline(q_high_est)
        p_low.fit(X_tr, y[tr_idx])
        p_high.fit(X_tr, y[tr_idx])

        oof_q05[va_idx] = np.clip(p_low.predict(X_va), 0.0, None)
        oof_q95[va_idx] = np.clip(p_high.predict(X_va), 0.0, None)

    raw_coverage = float(np.mean((y >= oof_q05) & (y <= oof_q95)))
    nonconformity = np.maximum(oof_q05 - y, y - oof_q95)
    alpha = 0.10
    n = len(y)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    conformal_delta = float(max(0.0, np.quantile(nonconformity, q_level)))
    cal_low = np.clip(oof_q05 - conformal_delta, 0.0, None)
    cal_high = np.maximum(cal_low, oof_q95 + conformal_delta)
    calibrated_coverage = float(np.mean((y >= cal_low) & (y <= cal_high)))
    avg_interval_width = float(np.mean(cal_high - cal_low))

    print(
        f"  Quantile Coverage: raw={raw_coverage:.1%}, "
        f"conformal_calibrated={calibrated_coverage:.1%} "
        f"(delta=Rs.{conformal_delta:.1f}, avg_width=Rs.{avg_interval_width:.0f})"
    )

    # Holdout 80/20 evaluation + Baseline
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=SEED
    )
    holdout_stats = fit_imputation_stats(df.iloc[train_idx])
    X_hold_tr = transform_features(df.iloc[train_idx], holdout_stats)
    X_hold_te = transform_features(df.iloc[test_idx], holdout_stats)
    y_hold_tr, y_hold_te = y[train_idx], y[test_idx]

    holdout_metrics: dict[str, dict] = {}
    dummy = DummyRegressor(strategy="mean").fit(X_hold_tr, y_hold_tr)
    holdout_metrics["Baseline"] = eval_regression(y_hold_te, dummy.predict(X_hold_te))

    holdout_best_pipe = None
    for name, est in candidates.items():
        pipe = make_pipeline(est)
        pipe.fit(X_hold_tr, y_hold_tr)
        pred = np.clip(pipe.predict(X_hold_te), 0.0, None)
        holdout_metrics[name] = eval_regression(y_hold_te, pred)
        if name == best_model_name:
            holdout_best_pipe = pipe
            holdout_best_pred = pred

    # Fit holdout quantile pipelines for test_results.csv intervals
    hold_q_low_pipe = make_pipeline(q_low_est).fit(X_hold_tr, y_hold_tr)
    hold_q_high_pipe = make_pipeline(q_high_est).fit(X_hold_tr, y_hold_tr)
    hold_low = np.clip(
        hold_q_low_pipe.predict(X_hold_te) - conformal_delta, 0.0, None
    )
    hold_high = np.maximum(
        hold_low, hold_q_high_pipe.predict(X_hold_te) + conformal_delta
    )

    # Aggregate OOF performance (Store-level & Outlet x Category)
    oof_full_features = transform_features(df, fit_imputation_stats(df))
    oof_df = pd.DataFrame(
        {
            "Item_Identifier": df["Item_Identifier"],
            "Outlet_Identifier": df["Outlet_Identifier"],
            "Outlet_Type": oof_full_features["Outlet_Type"],
            "Item_Category": oof_full_features["Item_Category"],
            "MRP_Cluster": oof_full_features["MRP_Cluster"],
            "Item_MRP": df["Item_MRP"],
            "Actual": y,
            "Predicted": best_oof,
            "Lower_90": cal_low,
            "Upper_90": cal_high,
        }
    )
    oof_df.to_csv(MODELS_DIR / "oof_results.csv", index=False)

    agg_store = oof_df.groupby("Outlet_Identifier")[["Actual", "Predicted"]].sum()
    store_mape = float(
        np.mean(np.abs(agg_store["Actual"] - agg_store["Predicted"]) / agg_store["Actual"])
    )
    store_r2 = float(r2_score(agg_store["Actual"], agg_store["Predicted"]))

    agg_seg = oof_df.groupby(["Outlet_Identifier", "Item_Category"])[
        ["Actual", "Predicted"]
    ].sum()
    seg_mape = float(
        np.mean(np.abs(agg_seg["Actual"] - agg_seg["Predicted"]) / agg_seg["Actual"])
    )
    seg_r2 = float(r2_score(agg_seg["Actual"], agg_seg["Predicted"]))

    # Top-Quartile High-Revenue SKU detection (OOF)
    top_q_thresh = float(np.quantile(y, 0.75))
    top_q_auc = float(roc_auc_score((y >= top_q_thresh).astype(int), best_oof))

    baseline_rmse = holdout_metrics["Baseline"]["RMSE"]
    rmse_reduction_pct = float(
        (baseline_rmse - grouped_cv_metrics[best_model_name]["RMSE"]) / baseline_rmse
    )

    print(
        f"  Store Roll-up (n={len(agg_store)}): R2={store_r2:.4f}, MAPE={store_mape:.2%} "
        f"(Accuracy={1 - store_mape:.2%})"
    )
    print(
        f"  Outlet x Category Roll-up (n={len(agg_seg)}): R2={seg_r2:.4f}, MAPE={seg_mape:.2%} "
        f"(Accuracy={1 - seg_mape:.2%})"
    )
    print(f"  Top-Quartile SKU ROC-AUC (Sales >= Rs.{top_q_thresh:.0f}): {top_q_auc:.4f}")

    # Save holdout test_results.csv for residual diagnostics
    test_results_df = pd.DataFrame(
        {
            "Actual": y_hold_te,
            "Predicted": holdout_best_pred,
            "Lower_90": hold_low,
            "Upper_90": hold_high,
            "Outlet_Identifier": df.iloc[test_idx]["Outlet_Identifier"].values,
            "Outlet_Type": X_hold_te["Outlet_Type"].values,
            "Item_Category": X_hold_te["Item_Category"].values,
            "MRP_Cluster": X_hold_te["MRP_Cluster"].values,
            "Item_MRP": X_hold_te["Item_MRP"].values,
        }
    )
    test_results_df.to_csv(MODELS_DIR / "test_results.csv", index=False)

    # Grouped Permutation Importance on holdout best model
    print("Computing permutation feature importance...")
    perm = permutation_importance(
        holdout_best_pipe,
        X_hold_te,
        y_hold_te,
        n_repeats=8,
        random_state=SEED,
        scoring="r2",
        n_jobs=-1,
    )
    imp_raw = np.maximum(0.0, perm.importances_mean)
    imp_norm = imp_raw / imp_raw.sum() if imp_raw.sum() > 0 else imp_raw
    imp_df = (
        pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Importance": imp_norm,
                "Importance_Pct": np.round(imp_norm * 100.0, 2),
                "R2_Drop": np.round(perm.importances_mean, 5),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    # Fit final production models on 100% of Train.csv
    print("Fitting final production models on full training set...")
    full_stats = fit_imputation_stats(df)
    X_full = transform_features(df, full_stats)

    final_model = make_pipeline(candidates[best_model_name]).fit(X_full, y)
    final_q_low = make_pipeline(q_low_est).fit(X_full, y)
    final_q_high = make_pipeline(q_high_est).fit(X_full, y)

    residuals = y_hold_te - holdout_best_pred
    holdout_metrics["error_quantiles"] = {
        "p10": float(np.percentile(residuals, 10)),
        "p90": float(np.percentile(residuals, 90)),
    }

    metrics_payload = {
        "holdout": holdout_metrics,
        "grouped_cv": grouped_cv_metrics,
        "best_model_name": best_model_name,
        "rmse_reduction_vs_baseline": rmse_reduction_pct,
        "conformal": {
            "target_coverage": 0.90,
            "raw_coverage": raw_coverage,
            "calibrated_coverage": calibrated_coverage,
            "conformal_delta": conformal_delta,
            "avg_interval_width": avg_interval_width,
        },
        "aggregate": {
            "store_count": int(len(agg_store)),
            "store_r2": store_r2,
            "store_mape": store_mape,
            "store_accuracy_pct": float((1.0 - store_mape) * 100.0),
            "segment_count": int(len(agg_seg)),
            "segment_r2": seg_r2,
            "segment_mape": seg_mape,
            "segment_accuracy_pct": float((1.0 - seg_mape) * 100.0),
        },
        "classification": {
            "high_value_threshold": top_q_thresh,
            "top_quartile_roc_auc": top_q_auc,
        },
    }

    feature_bins = {
        "mrp_bins": MRP_BINS,
        "mrp_labels": MRP_LABELS,
        "age_bins": AGE_BINS,
        "age_labels": AGE_LABELS,
        "item_weight_range": [
            float(df["Item_Weight"].min()),
            float(df["Item_Weight"].max()),
        ],
        "item_visibility_range": [
            float(df["Item_Visibility"].min()),
            float(df["Item_Visibility"].max()),
        ],
        "item_mrp_range": [
            float(df["Item_MRP"].min()),
            float(df["Item_MRP"].max()),
        ],
        "outlet_age_range": [
            float(2013 - df["Outlet_Establishment_Year"].max()),
            float(2013 - df["Outlet_Establishment_Year"].min()),
        ],
    }

    pipeline_meta = {
        "stats": full_stats,
        "options": {
            col: sorted(X_full[col].unique().tolist()) for col in CATEGORICAL_FEATURES
        },
        "background_sample": X_full.sample(n=min(120, len(X_full)), random_state=SEED),
    }

    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(final_model, f)
    with open(MODELS_DIR / "quantile_low.pkl", "wb") as f:
        pickle.dump(final_q_low, f)
    with open(MODELS_DIR / "quantile_high.pkl", "wb") as f:
        pickle.dump(final_q_high, f)
    with open(MODELS_DIR / "feature_bins.pkl", "wb") as f:
        pickle.dump(feature_bins, f)
    with open(MODELS_DIR / "feature_names.pkl", "wb") as f:
        pickle.dump(FEATURE_COLUMNS, f)
    with open(MODELS_DIR / "metrics.pkl", "wb") as f:
        pickle.dump(metrics_payload, f)
    with open(MODELS_DIR / "pipeline_meta.pkl", "wb") as f:
        pickle.dump(pipeline_meta, f)

    print("\nAll upgraded artifacts saved successfully in models/!")


if __name__ == "__main__":
    main()
