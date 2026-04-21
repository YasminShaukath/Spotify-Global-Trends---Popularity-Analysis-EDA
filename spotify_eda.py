# ============================================
# EXPLORATORY DATA ANALYSIS (EDA)
# DATASET: Spotify Global Trends
# ============================================

# ========== 1. IMPORT LIBRARIES ==========
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 2. LOAD DATASET ==========
df = pd.read_csv(r"C:\Users\nabee\Downloads\spotify_global_trends.csv")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== DATASET INFO =====")
print(df.info())

print("\n===== SUMMARY STATISTICS =====")
print(df.describe())

# ========== 3. DATA CLEANING ==========
print("\n===== CHECKING MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== CHECKING DUPLICATES =====")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.dropna()

# ========== 4. DATA PREPROCESSING ==========
df.columns = df.columns.str.lower()

print("\n===== COLUMN NAMES =====")
print(df.columns)

# Separate columns
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

print("\nNumeric Columns:", num_cols)
print("Categorical Columns:", cat_cols)

# ========== 5. DATA VISUALIZATION ==========

sns.set(style="whitegrid")

# ---------- GRAPH 1: Histogram ----------
plt.figure()
df[num_cols].hist(figsize=(8,6))
plt.tight_layout()
plt.show()

print("Observation: Numeric features show different distributions; some are skewed.")

# ---------- GRAPH 2: Correlation Heatmap ----------
plt.figure()
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

print("Observation: Some variables have positive or negative correlation.")

# ---------- GRAPH 3: Boxplot ----------
plt.figure()
df[num_cols].plot(kind='box')
plt.title("Boxplot of Numeric Features")
plt.show()

print("Observation: Outliers are present in certain features.")

# ---------- GRAPH 4: Bar Chart (Categorical) ----------
if len(cat_cols) > 0:
    plt.figure()
    df[cat_cols[0]].value_counts().head(10).plot(kind='bar')
    plt.title(f"Top Categories in {cat_cols[0]}")
    plt.xticks(rotation=45)
    plt.show()

    print("Observation: Few categories dominate the dataset.")

# ---------- GRAPH 5: Scatter Plot ----------
if len(num_cols) >= 2:
    plt.figure()
    plt.scatter(df[num_cols[0]], df[num_cols[1]])
    plt.xlabel(num_cols[0])
    plt.ylabel(num_cols[1])
    plt.title("Scatter Plot")
    plt.show()

    print("Observation: Shows relationship between two numeric variables.")

# ========== 6. FINAL CONCLUSION ==========
print("\n===== FINAL CONCLUSION =====")
print("""
1. Data cleaning improved quality by removing null values and duplicates.
2. Numeric variables show varied distributions.
3. Some features are correlated.
4. Outliers exist in the dataset.
5. Certain categories appear more frequently than others.
6. Visualizations help identify patterns and relationships.
""")