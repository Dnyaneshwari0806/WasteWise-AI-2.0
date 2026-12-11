
import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("\n===== DATE RANGE =====")
train["date"] = pd.to_datetime(train["date"], errors="coerce")
print("Start:", train["date"].min())
print("End:", train["date"].max())

print("\n===== CATEGORICAL DISTRIBUTION =====")

for col in ["staff_experience", "waste_category"]:
    print(f"\n{col}:")
    print(train[col].value_counts(dropna=False))

print("\n===== DAY OF WEEK =====")
print(train["day_of_week"].value_counts().sort_index())

print("\n===== SPECIAL EVENT =====")
print(train["special_event"].value_counts())

print("\n===== ID VALIDATION =====")
print("Train unique IDs:", train["ID"].nunique())
print("Test unique IDs:", test["ID"].nunique())
print("Common IDs:", len(set(train["ID"]) & set(test["ID"])))

print("\n===== TARGET DISTRIBUTION =====")
print(train["food_waste_kg"].describe())

Q1 = train["food_waste_kg"].quantile(0.25)
Q3 = train["food_waste_kg"].quantile(0.75)
IQR = Q3 - Q1

upper = Q3 + 1.5 * IQR
lower = Q1 - 1.5 * IQR

outliers = train[
    (train["food_waste_kg"] > upper) |
    (train["food_waste_kg"] < lower)
]

print("\n===== POTENTIAL OUTLIERS =====")
print("Outlier count:", len(outliers))
print(outliers[["ID", "meals_served", "past_waste_kg",
                "food_waste_kg"]].head(10))

print("\n===== DATA QUALITY CHECK COMPLETED =====")
