
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Model Evaluation | WasteWise AI",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Evaluation & Explainability")
st.caption("Evaluate trained machine learning models and understand their predictions.")

MODEL_PATH = "models/best_model.joblib"
REPORT_PATH = "reports/model_comparison.csv"

# Check required files
if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run: python src/train_model.py")
    st.stop()

if not os.path.exists(REPORT_PATH):
    st.error("Model comparison report not found.")
    st.stop()

# Load model and comparison report
model = joblib.load(MODEL_PATH)
report = pd.read_csv(REPORT_PATH)

# Identify the best model
estimator = model.named_steps["model"]
best_model_name = type(estimator).__name__

st.subheader("🏆 Selected Model")
st.success(f"Best model selected during training: {best_model_name}")

# Model comparison
st.subheader("📈 Model Performance Comparison")

st.dataframe(report, use_container_width=True)

# Identify metric columns without assuming exact capitalization
column_map = {col.lower(): col for col in report.columns}

mae_col = column_map.get("mae")
rmse_col = column_map.get("rmse")
r2_col = column_map.get("r2")

if mae_col:
    st.markdown("### Performance Metrics")

    best_row = report.loc[report[mae_col].idxmin()]

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{best_row[mae_col]:.3f} kg")

    if rmse_col:
        col2.metric("RMSE", f"{best_row[rmse_col]:.3f} kg")

    if r2_col:
        col3.metric("R² Score", f"{best_row[r2_col]:.4f}")

    st.caption(
        "Metrics above are from the best row in the saved validation report. "
        "MAE and RMSE are measured in kilograms."
    )

# Comparison chart
st.subheader("📊 Model Comparison Chart")

if mae_col and "Model" in report.columns:
    chart_data = report.set_index("Model")[[mae_col]]
    st.bar_chart(chart_data)
else:
    st.info("A Model column and MAE column are required for this chart.")

# Feature importance
st.divider()
st.subheader("🔍 Feature Importance")

if hasattr(estimator, "feature_importances_"):
    try:
        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        importances = estimator.feature_importances_

        if len(feature_names) == len(importances):
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            )

            st.write("Features with the greatest influence on model predictions:")

            st.bar_chart(
                importance_df.head(15).set_index("Feature")
            )

            st.dataframe(importance_df, use_container_width=True)
        else:
            st.warning("Feature names and importance values do not match.")

    except Exception as e:
        st.warning(f"Could not calculate feature importance: {e}")
else:
    st.info("The selected estimator does not provide feature importance values.")

# Methodology
st.divider()
st.subheader("ℹ️ Understanding the Metrics")

st.markdown("""
- **MAE:** Average absolute difference between predicted and actual food waste.
  Lower is better.
- **RMSE:** Penalizes larger prediction errors more heavily.
  Lower is better.
- **R² Score:** Measures how much variation in the target is explained by the model.
  Closer to 1 is generally better.
- **Feature Importance:** Shows the relative contribution of input features
  to a tree-based model's predictions. It does not prove causation.
""")
