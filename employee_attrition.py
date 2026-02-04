import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# 1. Load Dataset
# ==========================
df = pd.read_csv("employee_attrition.csv")

print("✅ Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:\n", df.head())

# ==========================
# 2. Exploratory Data Analysis
# ==========================

print("\nMissing Values:\n", df.isnull().sum())

print("\nAttrition Distribution:\n", df["Attrition"].value_counts())

# Plot 1: Attrition Count
sns.countplot(x="Attrition", data=df)
plt.title("Attrition Count Plot")
plt.show()

# Plot 2: Attrition vs Department
plt.figure(figsize=(8,5))
sns.countplot(x="Department", hue="Attrition", data=df)
plt.title("Attrition by Department")
plt.xticks(rotation=30)
plt.show()

# Plot 3: Monthly Income Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["MonthlyIncome"], kde=True)
plt.title("Monthly Income Distribution")
plt.show()

# ==========================
# 3. Data Preprocessing
# ==========================

# Convert Attrition to Binary
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

# Encode Categorical Columns
df = pd.get_dummies(df, drop_first=True)

# Features and Target
