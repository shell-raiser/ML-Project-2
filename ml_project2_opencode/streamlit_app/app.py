import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Residential Real-Estate Valuation", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

st.title("Residential Real-Estate Valuation")
st.markdown(
    "**AIT511 ML Project 2 — Problem 4.1.** Estimate the median house value of a "
    "California census block from its property characteristics and location. "
    "The model is a LightGBM regressor selected from nine candidates in "
    "`notebooks/eda_modeling.ipynb`."
)
st.caption(
    "Note: the supplied file `ames_housing_v2.csv` contains the California Housing "
    "schema and is used here as the California Housing dataset."
)


@st.cache_resource
def load_artifact(name):
    return joblib.load(os.path.join(MODEL_DIR, name))


@st.cache_resource
def load_metadata():
    with open(os.path.join(MODEL_DIR, "model_metadata.json")) as handle:
        return json.load(handle)


@st.cache_data
def load_table(name):
    return pd.read_csv(os.path.join(MODEL_DIR, name))


def add_engineered_features(frame):
    frame = frame.copy()
    frame["rooms_per_household"] = frame["total_rooms"] / frame["households"]
    frame["bedrooms_per_room"] = frame["total_bedrooms"] / frame["total_rooms"]
    frame["population_per_household"] = frame["population"] / frame["households"]
    return frame.replace([np.inf, -np.inf], np.nan)


try:
    model = load_artifact("final_model.joblib")
    metadata = load_metadata()
    comparison = load_table("model_comparison.csv")
    predictions = load_table("test_predictions.csv")
    importance = load_table("feature_importance.csv")
except Exception as exc:
    st.error(f"Model artifacts could not be loaded from `{MODEL_DIR}`: {exc}")
    st.stop()

feature_columns = metadata["feature_columns"]
categories = metadata["ocean_categories"]
metrics = metadata["best_metrics"]
target_summary = metadata["target_summary"]

with st.sidebar:
    st.header("Model card")
    st.write(f"**Selected model:** {metadata['best_model']}")
    st.write(f"**Course:** {metadata['course']}")
    st.write(f"**Training rows:** {metadata['n_rows']:,}")
    st.divider()
    st.write(f"Test MAE: ${metrics['MAE']:,.0f}")
    st.write(f"Test RMSE: ${metrics['RMSE']:,.0f}")
    st.write(f"Test R2: {metrics['R2']:.4f}")
    st.divider()
    st.caption("Artifacts: models/final_model.joblib, model_metadata.json")

input_col, result_col = st.columns([1, 1.4], gap="large")

with input_col:
    st.header("Property characteristics")
    with st.form("prediction_form"):
        ocean_proximity = st.selectbox("Ocean proximity", categories, index=0)
        longitude = st.number_input("Longitude", -124.35, -114.31, -118.49, 0.01, format="%.2f")
        latitude = st.number_input("Latitude", 32.54, 41.95, 34.26, 0.01, format="%.2f")
        housing_median_age = st.number_input("Housing median age (years)", 1, 52, 29)
        total_rooms = st.number_input("Total rooms", 2, 39320, 2127)
        total_bedrooms = st.number_input("Total bedrooms", 1, 6445, 435)
        population = st.number_input("Population", 3, 35682, 1166)
        households = st.number_input("Households", 1, 6082, 409)
        median_income = st.number_input("Median income (tens of thousands USD)", 0.5, 15.0, 3.5348, 0.0001, format="%.4f")
        submitted = st.form_submit_button("Predict median house value", use_container_width=True)

with result_col:
    st.header("Prediction")
    if submitted:
        raw = pd.DataFrame([{
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income,
            "ocean_proximity": ocean_proximity,
        }])
        features = add_engineered_features(raw)[feature_columns]
        predicted_value = float(model.predict(features)[0])

        st.metric("Estimated median house value", f"${predicted_value:,.0f}")
        st.caption(
            f"Model: {metadata['best_model']} | "
            f"Expected error (RMSE): ±${metrics['RMSE']:,.0f}"
        )
        low, high = target_summary["min"], target_summary["max"]
        ratio = float(np.clip((predicted_value - low) / (high - low), 0, 1))
        st.progress(ratio, text="Position within observed price range ($15k–$500k)")
        st.write(
            f"For reference, the dataset median is ${target_summary['median']:,.0f} "
            f"and the mean is ${target_summary['mean']:,.0f}."
        )
    else:
        st.info("Fill in the property characteristics and press **Predict** to see the estimate.")

st.divider()
st.header("Model diagnostics")

tab_compare, tab_fit, tab_importance, tab_geo = st.tabs(
    ["Model comparison", "Prediction quality", "Feature importance", "Geography"]
)

with tab_compare:
    st.caption("Held-out test performance; lower RMSE and higher R2 are better.")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order_rmse = comparison.sort_values("RMSE")
    axes[0].barh(order_rmse["Model"], order_rmse["RMSE"], color="#3b82f6")
    axes[0].set_xlabel("RMSE (USD)")
    axes[0].set_title("Test RMSE by model")
    order_r2 = comparison.sort_values("R2")
    axes[1].barh(order_r2["Model"], order_r2["R2"], color="#10b981")
    axes[1].set_xlabel("R2")
    axes[1].set_title("Test R2 by model")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(comparison.round(2), use_container_width=True, hide_index=True)

with tab_fit:
    st.caption(f"Held-out predictions from the selected model ({metadata['n_test']:,} blocks).")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(predictions["actual"], predictions["predicted"], alpha=0.25, s=10, color="#3b82f6")
    limits = [predictions["actual"].min(), predictions["actual"].max()]
    axes[0].plot(limits, limits, "r--", lw=1.5)
    axes[0].set_xlabel("Actual (USD)")
    axes[0].set_ylabel("Predicted (USD)")
    axes[0].set_title("Actual vs predicted")
    axes[1].hist(predictions["residual"], bins=60, color="#f59e0b")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Actual - predicted (USD)")
    axes[1].set_title("Residual distribution")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_importance:
    st.caption("Permutation importance: drop in test R2 when a feature is shuffled.")
    ordered = importance.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ordered["feature"], ordered["importance_mean"],
            xerr=ordered["importance_std"], color="#8b5cf6")
    ax.set_xlabel("Mean decrease in R2")
    ax.set_title(f"Feature importance — {metadata['best_model']}")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(importance.round(4), use_container_width=True, hide_index=True)

with tab_geo:
    st.caption("Held-out blocks positioned by coordinates and colored by actual value.")
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        predictions["longitude"], predictions["latitude"],
        c=predictions["actual"], cmap="viridis", s=8, alpha=0.6,
    )
    fig.colorbar(scatter, ax=ax, label="Median house value (USD)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Geographic distribution of house values")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
