
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Create reports directory
os.makedirs("reports", exist_ok=True)

# 2. Load dataset and trained model
print("\n===== MODEL EVALUATION =====")

df = pd.read_csv("data/train.csv")

model = joblib.load("models/best_model.joblib")

# 3. Standardize categorical values
for col in ["staff_experience", "waste_category"]:
    df[col] = (
        df[col].astype("object")
        .apply(
            lambda x: x.strip().lower().capitalize()
            if isinstance(x, str) else np.nan
        )
    )

# 4. Date feature engineering
df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_year"] = df["date"].dt.day_of_year

df = df.dropna(subset=["date"])

# 5. Chronological sorting
df = df.sort_values("date").reset_index(drop=True)

# 6. Separate features and target
X = df.drop(columns=["ID", "date", "food_waste_kg"])
y = df["food_waste_kg"]

# 7. Same 80:20 chronological split
split = int(len(df) * 0.80)

X_val = X.iloc[split:]
y_val = y.iloc[split:]

print("Validation records:", len(X_val))

# 8. Generate predictions
predictions = model.predict(X_val)

# 9. Calculate evaluation metrics
mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))
r2 = r2_score(y_val, predictions)

print("\n===== PERFORMANCE METRICS =====")
print(f"MAE:  {mae:.3f} kg")
print(f"RMSE: {rmse:.3f} kg")
print(f"R2:   {r2:.4f}")

# Save metrics
metrics = pd.DataFrame([{
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

metrics.to_csv("reports/evaluation_metrics.csv", index=False)

# 10. Save actual vs predicted values
evaluation_df = pd.DataFrame({
    "Actual_Waste": y_val.values,
    "Predicted_Waste": predictions,
    "Residual": y_val.values - predictions
})

evaluation_df.to_csv(
    "reports/predictions.csv",
    index=False
)

# 11. Actual vs Predicted graph
plt.figure(figsize=(8, 6))

plt.scatter(y_val, predictions, alpha=0.7)

min_value = min(y_val.min(), predictions.min())
max_value = max(y_val.max(), predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Food Waste (kg)")
plt.ylabel("Predicted Food Waste (kg)")
plt.title("Actual vs Predicted Food Waste")
plt.tight_layout()

plt.savefig("reports/actual_vs_predicted.png")
plt.close()

# 12. Residual distribution
residuals = y_val.values - predictions

plt.figure(figsize=(8, 6))

plt.hist(residuals, bins=25, edgecolor="black")

plt.axvline(0, linestyle="--")

plt.xlabel("Prediction Error (kg)")
plt.ylabel("Frequency")
plt.title("Residual Error Distribution")
plt.tight_layout()

plt.savefig("reports/residual_distribution.png")
plt.close()

# 13. Feature importance
preprocessor = model.named_steps["preprocessor"]
trained_model = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importances = trained_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

top_features = importance_df.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Top 15 Feature Importances")
plt.tight_layout()

plt.savefig("reports/feature_importance.png")
plt.close()

print("\n===== REPORTS GENERATED =====")
print("1. reports/evaluation_metrics.csv")
print("2. reports/predictions.csv")
print("3. reports/actual_vs_predicted.png")
print("4. reports/residual_distribution.png")
print("5. reports/feature_importance.csv")
print("6. reports/feature_importance.png")

print("\n===== EVALUATION COMPLETED =====")
