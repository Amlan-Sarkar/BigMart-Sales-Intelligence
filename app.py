"""BigMart Sales Intelligence & Prediction — Upgraded Streamlit Application."""

from __future__ import annotations

import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.pipeline import (
    CATEGORY_LABELS,
    OUTLET_PROFILES,
    REFERENCE_YEAR,
    map_encoded_feature_to_base,
    transform_features,
)

# ============================================================================
# PAGE CONFIG & MINIMAL THEME-SAFE STYLING
# ============================================================================
st.set_page_config(
    page_title="BigMart Sales Intelligence",
    page_icon="🏬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 0.85rem 1rem;
        border-radius: 0.6rem;
        min-height: 132px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.25rem, 1.65vw, 1.65rem);
    }
    [data-testid="stMetricValue"] > div {
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
        line-height: 1.2;
    }
    [data-testid="stMetricLabel"] > div > p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


# ============================================================================
# LOAD ARTIFACTS
# ============================================================================
@st.cache_resource
def load_artifacts():
    required = [
        "best_model.pkl",
        "quantile_low.pkl",
        "quantile_high.pkl",
        "metrics.pkl",
        "feature_bins.pkl",
        "pipeline_meta.pkl",
    ]
    missing = [f for f in required if not (MODELS_DIR / f).exists()]
    if missing:
        st.error(f"Missing model artifacts in `models/`: {', '.join(missing)}")
        st.info("Run `python train.py` to generate all model artifacts.")
        st.stop()

    with open(MODELS_DIR / "best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / "quantile_low.pkl", "rb") as f:
        q_low = pickle.load(f)
    with open(MODELS_DIR / "quantile_high.pkl", "rb") as f:
        q_high = pickle.load(f)
    with open(MODELS_DIR / "metrics.pkl", "rb") as f:
        metrics_data = pickle.load(f)
    with open(MODELS_DIR / "feature_bins.pkl", "rb") as f:
        feature_bins = pickle.load(f)
    with open(MODELS_DIR / "pipeline_meta.pkl", "rb") as f:
        pipeline_meta = pickle.load(f)

    return model, q_low, q_high, metrics_data, feature_bins, pipeline_meta


@st.cache_resource
def get_shap_explainer(_model_pipeline):
    estimator = _model_pipeline.named_steps["model"]
    try:
        return shap.TreeExplainer(estimator)
    except Exception:
        return None


@st.cache_data
def load_csv_if_exists(filename: str) -> pd.DataFrame | None:
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


model, q_low_model, q_high_model, metrics_data, feature_bins, pipeline_meta = load_artifacts()
shap_explainer = get_shap_explainer(model)
importance_df = load_csv_if_exists("feature_importance.csv")
oof_df = load_csv_if_exists("oof_results.csv")
test_results_df = load_csv_if_exists("test_results.csv")

best_model_name = metrics_data["best_model_name"]
grouped_cv = metrics_data["grouped_cv"]
holdout_metrics = metrics_data["holdout"]
conformal_info = metrics_data["conformal"]
aggregate_info = metrics_data["aggregate"]
cls_info = metrics_data["classification"]
conformal_delta = conformal_info["conformal_delta"]
high_value_thresh = cls_info["high_value_threshold"]
best_cv = grouped_cv[best_model_name]
best_holdout = holdout_metrics[best_model_name]


def predict_with_intervals(X_feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds = np.clip(model.predict(X_feat), 0.0, None)
    lows = np.clip(q_low_model.predict(X_feat) - conformal_delta, 0.0, None)
    highs = np.maximum(lows, q_high_model.predict(X_feat) + conformal_delta)
    lows = np.minimum(lows, preds)
    highs = np.maximum(highs, preds)
    return preds, lows, highs


def compute_row_shap(X_row: pd.DataFrame) -> tuple[float, pd.DataFrame] | tuple[None, None]:
    if shap_explainer is None:
        return None, None
    pre = model.named_steps["pre"]
    X_enc = pre.transform(X_row)
    enc_names = pre.get_feature_names_out()
    shap_vals = shap_explainer.shap_values(X_enc)
    base_val = float(np.atleast_1d(shap_explainer.expected_value)[0])

    grouped: dict[str, float] = {}
    for enc_name, val in zip(enc_names, shap_vals[0]):
        base_feat = map_encoded_feature_to_base(enc_name)
        grouped[base_feat] = grouped.get(base_feat, 0.0) + float(val)

    shap_df = (
        pd.DataFrame(
            [{"Feature": k, "Impact_INR": v, "AbsImpact": abs(v)} for k, v in grouped.items()]
        )
        .sort_values("AbsImpact", ascending=False)
        .reset_index(drop=True)
    )
    return base_val, shap_df


def warn_if_outside_range(value: float, range_key: str, label: str) -> None:
    bounds = feature_bins.get(range_key)
    if not bounds:
        return
    lo, hi = bounds
    if value < lo or value > hi:
        st.caption(f"⚠️ {label} = {value:g} is outside training range [{lo:g}, {hi:g}].")


# ============================================================================
# SIDEBAR SUMMARY
# ============================================================================
with st.sidebar:
    st.markdown("### 🏬 BigMart Intelligence")
    st.caption(f"Production Model: **{best_model_name}**")
    st.metric("Store Roll-Up Accuracy", f"{aggregate_info['store_accuracy_pct']:.2f}%", f"R² {aggregate_info['store_r2']:.4f}")
    st.metric("90% Interval Coverage", f"{conformal_info['calibrated_coverage']:.1%}", f"Conformal Δ ±₹{conformal_delta:.0f}")
    st.metric("Top-Quartile SKU AUC", f"{cls_info['top_quartile_roc_auc']:.4f}", f"Threshold ≥ ₹{high_value_thresh:,.0f}")
    st.metric(
        "SKU Grouped-CV R²",
        f"{best_cv['R2']:.4f}",
        f"-{metrics_data['rmse_reduction_vs_baseline']:.1%} RMSE vs Baseline",
        delta_color="inverse",
    )
    st.divider()
    st.caption("Validated via 5-fold GroupKFold grouped by `Item_Identifier` (zero product leakage).")


# ============================================================================
# HEADER & TABS
# ============================================================================
st.title("🏬 BigMart Sales Intelligence & Forecasting")
st.markdown(
    "Predict item-outlet sales with **calibrated 90% conformal intervals**, "
    "**live per-prediction SHAP drivers**, **price/store simulation**, and **batch portfolio roll-ups**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "💡 Sales Predictor & Simulator",
        "📦 Batch Forecast & Roll-Up",
        "📊 Model Performance",
        "🔍 Error Analysis",
    ]
)

# ============================================================================
# TAB 1: PREDICTOR, LIVE SHAP & WHAT-IF SIMULATOR
# ============================================================================
with tab1:
    st.subheader("Configure Product & Outlet")
    col1, col2 = st.columns(2)

    options = pipeline_meta["options"]

    with col1:
        st.markdown("**Product Profile**")
        cat_code = st.selectbox(
            "Item Category",
            options=["FD", "DR", "NC"],
            format_func=lambda c: CATEGORY_LABELS.get(c, c),
        )

        item_type = st.selectbox("Item Type", options=options["Item_Type"])

        fat_options = ["Non-Edible"] if cat_code == "NC" else ["Low Fat", "Regular"]
        item_fat = st.selectbox("Item Fat Content", options=fat_options)

        item_mrp = st.number_input(
            "Item MRP (₹)",
            min_value=10.0,
            max_value=275.0,
            value=150.0,
            step=1.0,
            help="Maximum Retail Price in Indian Rupees",
        )
        warn_if_outside_range(item_mrp, "item_mrp_range", "Item MRP")

        mrp_cluster = str(
            pd.cut(
                [item_mrp],
                bins=feature_bins["mrp_bins"],
                labels=feature_bins["mrp_labels"],
                include_lowest=True,
            )[0]
        )
        st.caption(f"Pricing Tier: **{mrp_cluster}**")

        item_weight = st.number_input(
            "Item Weight (kg)", min_value=1.0, max_value=30.0, value=12.65, step=0.25
        )
        warn_if_outside_range(item_weight, "item_weight_range", "Item Weight")

        item_visibility = st.slider(
            "Item Visibility (share of display area)",
            min_value=0.0,
            max_value=0.35,
            value=0.07,
            step=0.01,
        )
        warn_if_outside_range(item_visibility, "item_visibility_range", "Item Visibility")
        st.caption(
            f"Shelf Presence: **{'Visible' if item_visibility > 0 else 'Back-stocked (0 visibility)'}**"
        )

    with col2:
        st.markdown("**Outlet Profile**")
        outlet_choices = sorted(OUTLET_PROFILES.keys()) + ["CUSTOM"]
        selected_outlet = st.selectbox(
            "Outlet Store ID",
            options=outlet_choices,
            index=outlet_choices.index("OUT027"),
            help="Select a known BigMart store to auto-populate its profile, or choose CUSTOM.",
        )

        if selected_outlet != "CUSTOM":
            prof = OUTLET_PROFILES[selected_outlet]
            default_type = prof["Outlet_Type"]
            default_size = prof["Outlet_Size"]
            default_loc = prof["Outlet_Location_Type"]
            default_age = REFERENCE_YEAR - prof["Outlet_Establishment_Year"]
        else:
            default_type = "Supermarket Type1"
            default_size = "Medium"
            default_loc = "Tier 2"
            default_age = 15

        outlet_types = options["Outlet_Type"]
        outlet_sizes = options["Outlet_Size"]
        outlet_locs = options["Outlet_Location_Type"]

        outlet_type = st.selectbox(
            "Outlet Type",
            options=outlet_types,
            index=outlet_types.index(default_type) if default_type in outlet_types else 0,
        )
        outlet_size = st.selectbox(
            "Outlet Size",
            options=outlet_sizes,
            index=outlet_sizes.index(default_size) if default_size in outlet_sizes else 0,
        )
        outlet_location = st.selectbox(
            "Outlet Location Tier",
            options=outlet_locs,
            index=outlet_locs.index(default_loc) if default_loc in outlet_locs else 0,
        )
        outlet_age = st.slider(
            "Outlet Age (years as of 2013)",
            min_value=0,
            max_value=30,
            value=int(default_age),
            step=1,
        )
        warn_if_outside_range(outlet_age, "outlet_age_range", "Outlet Age")

    raw_row = pd.DataFrame(
        [
            {
                "Item_Category": cat_code,
                "Item_Fat_Content": item_fat,
                "Item_Type": item_type,
                "Item_MRP": item_mrp,
                "Item_Weight": item_weight,
                "Item_Visibility": item_visibility,
                "Outlet_Identifier": selected_outlet,
                "Outlet_Type": outlet_type,
                "Outlet_Size": outlet_size,
                "Outlet_Location_Type": outlet_location,
                "Outlet_Age": outlet_age,
            }
        ]
    )
    X_single = transform_features(raw_row, pipeline_meta["stats"])
    pred_arr, low_arr, high_arr = predict_with_intervals(X_single)
    pred_val = float(pred_arr[0])
    low_val = float(low_arr[0])
    high_val = float(high_arr[0])

    st.divider()
    st.subheader("Forecast & Risk Band")

    base_val, shap_df = compute_row_shap(X_single)
    base_display = base_val if base_val is not None else 2180.0
    vs_avg_pct = (pred_val / base_display - 1.0) if base_display > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            "Predicted Sales",
            f"₹{pred_val:,.0f}",
            f"{vs_avg_pct:+.0%} vs avg",
            delta_color="normal" if vs_avg_pct >= 0 else "inverse",
        )
    with m2:
        st.metric(
            "90% Conformal Range",
            f"₹{low_val:,.0f}–₹{high_val:,.0f}",
            f"Width ₹{(high_val - low_val):,.0f}",
            delta_color="off",
        )
    with m3:
        is_top_tier = pred_val >= high_value_thresh
        tier_label = "Top 25%" if is_top_tier else "Standard"
        st.metric(
            "Revenue Tier",
            tier_label,
            f"Cutoff ₹{high_value_thresh:,.0f}",
            delta_color="normal" if is_top_tier else "off",
        )
    with m4:
        st.metric("Unseen-Item CV R²", f"{best_cv['R2']:.3f}", f"MAE ±₹{best_cv['MAE']:,.0f}")

    # Live SHAP Driver Breakdown
    st.markdown("#### 🔍 Why This Forecast? (Live SHAP Feature Drivers)")
    if shap_df is not None:
        s_col1, s_col2 = st.columns([1.4, 1.0])
        with s_col1:
            top_shap = shap_df.head(8).copy()
            shap_chart = (
                alt.Chart(top_shap)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Impact_INR:Q", title="SHAP Impact (₹)"),
                    y=alt.Y("Feature:N", sort=alt.EncodingSortField(field="AbsImpact", order="descending"), title=None),
                    color=alt.condition(
                        alt.datum.Impact_INR >= 0,
                        alt.value("#10b981"),
                        alt.value("#ef4444"),
                    ),
                    tooltip=[
                        alt.Tooltip("Feature:N", title="Feature"),
                        alt.Tooltip("Impact_INR:Q", title="Impact (₹)", format="+,.0f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(shap_chart, width="stretch")
        with s_col2:
            st.caption(
                f"Dataset baseline average: **₹{base_val:,.0f}** → "
                f"Net SHAP adjustments: **₹{shap_df['Impact_INR'].sum():+,.0f}** → "
                f"Forecast: **₹{pred_val:,.0f}**"
            )
            display_shap = shap_df.head(6).copy()
            display_shap["Impact (₹)"] = display_shap["Impact_INR"].map(lambda v: f"{v:+,.0f}")
            st.dataframe(
                display_shap[["Feature", "Impact (₹)"]],
                width="stretch",
                hide_index=True,
            )

    # What-If Price & Outlet Simulator
    st.divider()
    st.markdown("#### 📈 What-If Price & Outlet Simulator")
    st.caption(
        "Simulated predicted sales across MRP price points (`₹35` to `₹265`) "
        "for all 4 outlet formats, holding this product's attributes constant."
    )

    mrp_grid = [35, 65, 95, 125, 155, 185, 215, 245, 265]
    sim_rows = []
    for otype in options["Outlet_Type"]:
        for mrp_pt in mrp_grid:
            sim_rows.append(
                {
                    "Item_Category": cat_code,
                    "Item_Fat_Content": item_fat,
                    "Item_Type": item_type,
                    "Item_MRP": float(mrp_pt),
                    "Item_Weight": item_weight,
                    "Item_Visibility": item_visibility,
                    "Outlet_Identifier": selected_outlet,
                    "Outlet_Type": otype,
                    "Outlet_Size": outlet_size,
                    "Outlet_Location_Type": outlet_location,
                    "Outlet_Age": outlet_age,
                }
            )
    sim_df = pd.DataFrame(sim_rows)
    sim_X = transform_features(sim_df, pipeline_meta["stats"])
    sim_df["Predicted_Sales"] = np.clip(model.predict(sim_X), 0.0, None)
    sim_pivot = sim_df.pivot(index="Item_MRP", columns="Outlet_Type", values="Predicted_Sales")
    st.line_chart(sim_pivot, height=320)

    # Exact comparison at the user's current Item_MRP across all 4 outlet formats
    curr_rows = [
        {
            "Item_Category": cat_code,
            "Item_Fat_Content": item_fat,
            "Item_Type": item_type,
            "Item_MRP": float(item_mrp),
            "Item_Weight": item_weight,
            "Item_Visibility": item_visibility,
            "Outlet_Identifier": selected_outlet,
            "Outlet_Type": otype,
            "Outlet_Size": outlet_size,
            "Outlet_Location_Type": outlet_location,
            "Outlet_Age": outlet_age,
        }
        for otype in options["Outlet_Type"]
    ]
    curr_df = pd.DataFrame(curr_rows)
    curr_df["Predicted_Sales"] = np.clip(
        model.predict(transform_features(curr_df, pipeline_meta["stats"])), 0.0, None
    )
    grocery_base = float(
        curr_df.loc[curr_df["Outlet_Type"] == "Grocery Store", "Predicted_Sales"].iloc[0]
    ) if "Grocery Store" in curr_df["Outlet_Type"].values else float(curr_df["Predicted_Sales"].min())

    st.caption(f"Predicted sales at current MRP (₹{item_mrp:,.0f}) across outlet formats:")
    u_cols = st.columns(len(curr_df))
    for col, (_, row) in zip(u_cols, curr_df.sort_values("Predicted_Sales").iterrows()):
        val = float(row["Predicted_Sales"])
        diff = val - grocery_base
        col.metric(
            row["Outlet_Type"],
            f"₹{val:,.0f}",
            f"+₹{diff:,.0f} vs Grocery" if diff > 1 else "Baseline format",
            delta_color="normal" if diff > 1 else "off",
        )


# ============================================================================
# TAB 2: BATCH CSV FORECAST & STORE ROLL-UP
# ============================================================================
with tab2:
    st.subheader("Batch SKU Forecasting & Store Revenue Roll-Up")
    st.caption(
        "Upload a CSV matching `data/Test.csv` columns, or run the built-in forecast on "
        "`data/Test.csv` (5,681 unseen product-outlet pairs)."
    )

    c_up, c_btn = st.columns([2, 1])
    with c_up:
        uploaded_file = st.file_uploader("Upload product-outlet CSV", type=["csv"])
    with c_btn:
        st.write("")
        st.write("")
        use_sample = st.button("Run Forecast on data/Test.csv", type="primary", width="stretch")

    batch_raw = None
    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)
    elif use_sample or "batch_sample_loaded" in st.session_state:
        sample_path = DATA_DIR / "Test.csv"
        if sample_path.exists():
            st.session_state["batch_sample_loaded"] = True
            batch_raw = pd.read_csv(sample_path)

    if batch_raw is not None:
        required_cols = {"Item_MRP", "Item_Type", "Item_Fat_Content", "Outlet_Type"}
        if not required_cols.issubset(batch_raw.columns):
            st.error(f"CSV must contain at least: {', '.join(sorted(required_cols))}")
        else:
            X_batch = transform_features(batch_raw, pipeline_meta["stats"])
            b_pred, b_low, b_high = predict_with_intervals(X_batch)

            out_df = batch_raw.copy()
            out_df["Predicted_Sales"] = np.round(b_pred, 2)
            out_df["Lower_90"] = np.round(b_low, 2)
            out_df["Upper_90"] = np.round(b_high, 2)
            out_df["High_Revenue_Flag"] = out_df["Predicted_Sales"] >= high_value_thresh

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Rows Forecasted", f"{len(out_df):,}")
            k2.metric("Portfolio Revenue", f"₹{out_df['Predicted_Sales'].sum():,.0f}")
            k3.metric("Mean SKU-Outlet Sales", f"₹{out_df['Predicted_Sales'].mean():,.0f}")
            k4.metric("High-Revenue SKUs", f"{int(out_df['High_Revenue_Flag'].sum()):,}")

            if "Outlet_Identifier" in out_df.columns:
                st.markdown("#### Store-Level Projected Revenue Roll-Up")
                store_agg = (
                    out_df.groupby("Outlet_Identifier", as_index=True)["Predicted_Sales"]
                    .agg(Total_Revenue="sum", Mean_Sales="mean", SKU_Count="count")
                    .sort_values("Total_Revenue", ascending=False)
                )
                r1, r2 = st.columns([1.3, 1.0])
                with r1:
                    st.bar_chart(store_agg["Total_Revenue"], height=300)
                with r2:
                    fmt_agg = store_agg.copy()
                    fmt_agg["Total_Revenue"] = fmt_agg["Total_Revenue"].map(lambda v: f"₹{v:,.0f}")
                    fmt_agg["Mean_Sales"] = fmt_agg["Mean_Sales"].map(lambda v: f"₹{v:,.0f}")
                    st.dataframe(fmt_agg, width="stretch")

            st.download_button(
                label="⬇️ Download Batch Forecast CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="bigmart_batch_forecast.csv",
                mime="text/csv",
            )
            st.dataframe(out_df.head(50), width="stretch", hide_index=True)


# ============================================================================
# TAB 3: MODEL PERFORMANCE & FEATURE IMPORTANCE
# ============================================================================
with tab3:
    st.subheader("Validated Out-of-Fold Performance (5-Fold GroupKFold)")

    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("Store Accuracy", f"{aggregate_info['store_accuracy_pct']:.2f}%", f"R² {aggregate_info['store_r2']:.4f}")
    v2.metric("Category×Store Acc.", f"{aggregate_info['segment_accuracy_pct']:.2f}%", f"R² {aggregate_info['segment_r2']:.4f}")
    v3.metric("90% Interval Coverage", f"{conformal_info['calibrated_coverage']:.1%}", f"Raw {conformal_info['raw_coverage']:.1%}")
    v4.metric("Top-25% SKU AUC", f"{cls_info['top_quartile_roc_auc']:.4f}", f"Sales ≥ ₹{high_value_thresh:,.0f}", delta_color="off")
    v5.metric("Best SKU CV R²", f"{best_cv['R2']:.4f}", f"RMSE ₹{best_cv['RMSE']:,.0f}")

    st.divider()
    st.markdown("#### Model Comparison: Grouped 5-Fold CV vs. 80/20 Holdout")
    rows = []
    for name, m in grouped_cv.items():
        hm = holdout_metrics.get(name, {})
        rows.append(
            {
                "Model": name,
                "Grouped CV R²": round(m["R2"], 4),
                "Grouped CV RMSE (₹)": round(m["RMSE"], 1),
                "Grouped CV MAE (₹)": round(m["MAE"], 1),
                "Holdout R²": round(hm.get("R2", np.nan), 4),
                "Holdout RMSE (₹)": round(hm.get("RMSE", np.nan), 1),
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("Grouped CV R²", ascending=False)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.bar_chart(comp_df.set_index("Model")[["Grouped CV R²", "Holdout R²"]], height=320, stack=False)

    if importance_df is not None:
        st.divider()
        st.markdown("#### Global Feature Importance (Holdout Permutation R² Drop)")
        chart_imp = importance_df.set_index("Feature")[["Importance_Pct"]].sort_values(
            "Importance_Pct", ascending=True
        )
        st.bar_chart(chart_imp, height=360, horizontal=True)


# ============================================================================
# TAB 4: ERROR ANALYSIS & METHODOLOGY
# ============================================================================
with tab4:
    st.subheader("Out-of-Fold Residual Diagnostics & Store Calibration")

    if oof_df is not None:
        st.markdown("#### 1. Store-Level Actual vs. Predicted Revenue (Out-of-Fold)")
        st.caption(
            f"Individual item rows contain natural demand noise, which cancels out when rolled up "
            f"to the store level (`R² = {aggregate_info['store_r2']:.4f}`, "
            f"`MAPE = {aggregate_info['store_mape']:.2%}`)."
        )
        store_comp = oof_df.groupby("Outlet_Identifier")[["Actual", "Predicted"]].sum()
        st.bar_chart(store_comp, height=320, stack=False)

        st.markdown("#### 2. Segment Error Breakdown by Outlet Type & Pricing Tier")
        oof_local = oof_df.copy()
        oof_local["Abs_Error"] = np.abs(oof_local["Actual"] - oof_local["Predicted"])
        oof_local["Covered_90"] = (oof_local["Actual"] >= oof_local["Lower_90"]) & (
            oof_local["Actual"] <= oof_local["Upper_90"]
        )
        oof_local["Band_Width"] = oof_local["Upper_90"] - oof_local["Lower_90"]

        e1, e2 = st.columns(2)
        with e1:
            by_outlet = (
                oof_local.groupby("Outlet_Type")
                .agg(
                    Rows=("Actual", "count"),
                    MAE=("Abs_Error", "mean"),
                    Mean_Band_Width=("Band_Width", "mean"),
                    Coverage_90=("Covered_90", "mean"),
                )
                .reset_index()
            )
            by_outlet["MAE"] = by_outlet["MAE"].map(lambda v: f"₹{v:,.0f}")
            by_outlet["Mean_Band_Width"] = by_outlet["Mean_Band_Width"].map(lambda v: f"₹{v:,.0f}")
            by_outlet["Coverage_90"] = by_outlet["Coverage_90"].map(lambda v: f"{v:.1%}")
            st.dataframe(by_outlet, width="stretch", hide_index=True)

        with e2:
            by_mrp = (
                oof_local.groupby("MRP_Cluster")
                .agg(
                    Rows=("Actual", "count"),
                    MAE=("Abs_Error", "mean"),
                    Mean_Band_Width=("Band_Width", "mean"),
                    Coverage_90=("Covered_90", "mean"),
                )
                .reset_index()
            )
            by_mrp["MAE"] = by_mrp["MAE"].map(lambda v: f"₹{v:,.0f}")
            by_mrp["Mean_Band_Width"] = by_mrp["Mean_Band_Width"].map(lambda v: f"₹{v:,.0f}")
            by_mrp["Coverage_90"] = by_mrp["Coverage_90"].map(lambda v: f"{v:.1%}")
            st.dataframe(by_mrp, width="stretch", hide_index=True)

        st.markdown("#### 3. Actual vs. Predicted Sales (Sampled Holdout Rows)")
        if test_results_df is not None:
            st.scatter_chart(
                test_results_df.sample(n=min(600, len(test_results_df)), random_state=42),
                x="Actual",
                y="Predicted",
                color="Outlet_Type" if "Outlet_Type" in test_results_df.columns else None,
                height=340,
            )

    st.info(
        "**How to Read These Numbers:** Individual product-store sales naturally fluctuate—even knowing the exact store and price tier "
        "only explains about **60%** of single-item variation (`R² = 0.6000`). To make forecasts practical for planning, the app pairs "
        "each prediction with a **90% range** showing the expected low-to-high spread, and rolls forecasts up to the **store at 95.9% accuracy** "
        "and **category at 94.9% accuracy**, where item-level noise averages out."
    )
