
import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("\n===== DATASET OVERVIEW =====")
print("Training shape:", train.shape)
print("Testing shape:", test.shape)

print("\n===== COLUMN NAMES =====")
print(train.columns.tolist())

print("\n===== FIRST 5 RECORDS =====")
print(train.head())

print("\n===== DATA TYPES =====")
print(train.dtypes)

print("\n===== MISSING VALUES =====")
print(train.isnull().sum())

print("\n===== DUPLICATES =====")
print("Duplicate rows:", train.duplicated().sum())

print("\n===== STATISTICAL SUMMARY =====")
print(train.describe(include="all"))
