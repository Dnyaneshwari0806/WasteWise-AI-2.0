
import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

common_ids = set(train["ID"]) & set(test["ID"])

train_idx = train.set_index("ID").loc[sorted(common_ids)]
test_idx = test.set_index("ID").loc[sorted(common_ids)]

common_cols = [
    col for col in test.columns
    if col != "ID" and col in train.columns
]

same = (
    train_idx[common_cols].astype("string")
    .eq(test_idx[common_cols].astype("string"))
    .all(axis=1)
)

print("===== TRAIN-TEST INTEGRITY CHECK =====")
print("Common IDs:", len(common_ids))
print("Identical feature rows:", same.sum())
print("Different feature rows:", (~same).sum())

print("\n===== ID RANGE =====")
print("Train:", train["ID"].min(), "-", train["ID"].max())
print("Test:", test["ID"].min(), "-", test["ID"].max())

print("\n===== CHECK COMPLETED =====")
