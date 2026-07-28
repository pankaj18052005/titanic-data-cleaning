"""
Task 1 - Data Cleaning & Preprocessing
Elevate Labs AI & ML Internship
Dataset: Titanic-Dataset.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # lets plots save without a screen
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
os.makedirs("images", exist_ok=True)


# ----------------------------------------------------------------------
# STEP 1 : IMPORT THE DATA AND EXPLORE IT
# ----------------------------------------------------------------------
df = pd.read_csv("Titanic-Dataset.csv")

print("=" * 60)
print("STEP 1 : EXPLORING THE RAW DATA")
print("=" * 60)
print("\nShape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn info (data types + non-null counts):")
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nStatistical summary of numeric columns:")
print(df.describe())

raw_rows, raw_cols = df.shape


# ----------------------------------------------------------------------
# STEP 2 : HANDLE MISSING VALUES
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2 : HANDLING MISSING VALUES")
print("=" * 60)

# 2a. Drop columns that are useless or too empty to save.
#     Cabin  -> 687 of 891 values missing (77%). Nothing to impute from.
#     Name   -> free text, unique per person, no predictive value as-is.
#     Ticket -> messy ID string, no consistent format.
#     PassengerId -> just a row number.
df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"], inplace=True)
print("\nDropped columns: Cabin, Name, Ticket, PassengerId")

# 2b. Age -> 177 missing. Filled with the MEDIAN (not the mean) because
#     Age is skewed and the median is not dragged around by extreme values.
age_median = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median)
print(f"Age        : filled {177} missing values with median = {age_median}")

# 2c. Embarked -> 2 missing. It is a category, so we use the MODE
#     (the most frequently occurring port).
embarked_mode = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(embarked_mode)
print(f"Embarked   : filled 2 missing values with mode = '{embarked_mode}'")

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# ----------------------------------------------------------------------
# STEP 3 : DETECT AND REMOVE OUTLIERS
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3 : OUTLIER DETECTION AND REMOVAL")
print("=" * 60)

# 3a. Visualise outliers with boxplots BEFORE removing anything.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df["Age"], ax=axes[0], color="#69b3a2")
axes[0].set_title("Age - BEFORE outlier removal")
sns.boxplot(x=df["Fare"], ax=axes[1], color="#e07a5f")
axes[1].set_title("Fare - BEFORE outlier removal")
plt.tight_layout()
plt.savefig("images/boxplot_before.png", dpi=120)
plt.close()
print("\nSaved: images/boxplot_before.png")


# 3b. The IQR rule.
#     Q1 = 25th percentile, Q3 = 75th percentile, IQR = Q3 - Q1
#     Anything below Q1 - 1.5*IQR or above Q3 + 1.5*IQR is an outlier.
def remove_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(data)
    cleaned = data[(data[column] >= lower) & (data[column] <= upper)]
    print(f"{column:10s}: bounds = [{lower:.2f}, {upper:.2f}] -> "
          f"removed {before - len(cleaned)} rows")
    return cleaned


print()
df = remove_outliers_iqr(df, "Fare")
df = remove_outliers_iqr(df, "Age")
df = df.reset_index(drop=True)
print(f"\nRows remaining: {len(df)}")

# 3c. Boxplots AFTER removal, to prove it worked.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df["Age"], ax=axes[0], color="#69b3a2")
axes[0].set_title("Age - AFTER outlier removal")
sns.boxplot(x=df["Fare"], ax=axes[1], color="#e07a5f")
axes[1].set_title("Fare - AFTER outlier removal")
plt.tight_layout()
plt.savefig("images/boxplot_after.png", dpi=120)
plt.close()
print("Saved: images/boxplot_after.png")


# ----------------------------------------------------------------------
# STEP 4 : ENCODE CATEGORICAL FEATURES INTO NUMBERS
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4 : ENCODING CATEGORICAL VARIABLES")
print("=" * 60)

# 4a. LABEL ENCODING for Sex - only two categories, so a simple 0/1 is safe.
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
print("\nSex      : label encoded  -> male = 0, female = 1")

# 4b. ONE-HOT ENCODING for Embarked - three unrelated ports. Label encoding
#     would falsely tell the model that S > Q > C. One-hot avoids that by
#     creating a separate 0/1 column for each port.
#     drop_first=True removes one redundant column (if not Q and not S, it is C).
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)
print("Embarked : one-hot encoded -> Embarked_Q, Embarked_S")

print("\nColumns now:", list(df.columns))
print("\nPreview:")
print(df.head())


# ----------------------------------------------------------------------
# STEP 5 : FEATURE SCALING (STANDARDIZATION)
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5 : STANDARDIZING NUMERIC FEATURES")
print("=" * 60)

# Standardization: (x - mean) / std  ->  mean becomes 0, std becomes 1.
# We do NOT scale 'Survived' (it is the target) or the 0/1 encoded columns.
numeric_cols = ["Age", "Fare", "SibSp", "Parch", "Pclass"]

print("\nBefore scaling:")
print(df[numeric_cols].describe().loc[["mean", "std", "min", "max"]])

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\nAfter scaling (mean ~ 0, std ~ 1):")
print(df[numeric_cols].describe().loc[["mean", "std", "min", "max"]])


# ----------------------------------------------------------------------
# STEP 6 : SAVE THE CLEANED DATASET
# ----------------------------------------------------------------------
df.to_csv("cleaned_titanic.csv", index=False)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print(f"Raw data     : {raw_rows} rows x {raw_cols} columns")
print(f"Cleaned data : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Missing values remaining: {df.isnull().sum().sum()}")
print("Saved: cleaned_titanic.csv")
print("\nFinal preview:")
print(df.head())
