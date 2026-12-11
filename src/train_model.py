
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# 1. Load dataset
df = pd.read_csv("data/train.csv")

print("\n===== DATA PREPARATION =====")
print("Original shape:", df.shape)

# 2. Standardize categorical values
for col in ["staff_experience", "waste_category"]:
    df[col] = (
        df[col].astype("object")
        .apply(lambda x: x.strip().lower().capitalize()
               if isinstance(x, str) else np.nan)
    )

# 3. Date feature engineering
df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_year"] = df["date"].dt.day_of_year

# Remove invalid dates
df = df.dropna(subset=["date"])

# 4. Sort chronologically
df = df.sort_values("date").reset_index(drop=True)

# 5. Separate features and target
X = df.drop(columns=["ID", "date", "food_waste_kg"])
y = df["food_waste_kg"]

# 6. Chronological 80:20 split
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_val = X.iloc[split:]

y_train = y.iloc[:split]
y_val = y.iloc[split:]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# 7. Identify column types
categorical_cols = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

# 8. Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# 9. Define models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}

# 10. Train and evaluate
results = []
best_mae = float("inf")
best_model = None
best_name = None

print("\n===== MODEL TRAINING =====")

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    print(f"\n{name}")
    print(f"MAE:  {mae:.3f} kg")
    print(f"RMSE: {rmse:.3f} kg")
    print(f"R2:   {r2:.4f}")

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_name = name

# 11. Save results and best model
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_comparison.csv", index=False)

joblib.dump(best_model, "models/best_model.joblib")

print("\n===== BEST MODEL =====")
print("Model:", best_name)
print("MAE:", round(best_mae, 3), "kg")

print("\nModel saved: models/best_model.joblib")
print("Comparison saved: reports/model_comparison.csv")
print("\n===== TRAINING COMPLETED =====")
