
import pandas as pd
from pathlib import Path

# STEP 1: Locate the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# STEP 2: Locate the original dataset
DATA_PATH = PROJECT_ROOT / "data" / "customer_churn_raw.csv"

# STEP 3: Load the CSV file
df = pd.read_csv(DATA_PATH)

# STEP 4: Display first five customers
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# STEP 5: Display last five customers
print("\n--- LAST 5 ROWS ---")
print(df.tail())

# STEP 6: Display number of rows and columns
print("\n--- DATASET SHAPE ---")
print(df.shape)

# STEP 7: Display column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# STEP 8: Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# STEP 9: Display dataset information
print("\n--- DATASET INFO ---")
df.info()

# STEP 10: Check missing values
print("\n--- MISSING VALUES ---")
print(df.isna().sum())

# STEP 11: Check duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# STEP 12: Check customer churn distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Churn"].value_counts())

# STEP 13: Numerical summary
print("\n--- NUMERICAL SUMMARY ---")
print(df.describe())

# STEP 14: Investigate blank values in TotalCharges

print("\n--- BLANK VALUES IN TOTALCHARGES ---")

blank_count = (
    df["TotalCharges"]
    .str.strip()
    .eq("")
    .sum()
)

print("Number of blank TotalCharges values:", blank_count)


# STEP 15: Display customers with blank TotalCharges

print("\n--- CUSTOMERS WITH BLANK TOTALCHARGES ---")

print(
    df[df["TotalCharges"].str.strip().eq("")][
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)

# STEP 16: Create a working copy

df_clean = df.copy()

# STEP 17: Convert TotalCharges into numerical values

df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"
)

print("\n--- TOTALCHARGES DATA TYPE AFTER CONVERSION ---")
print(df_clean["TotalCharges"].dtype)

# STEP 18: Check missing values after conversion

print("\n--- MISSING VALUES AFTER CONVERSION ---")
print(df_clean["TotalCharges"].isna().sum())

# STEP 19: Investigate missing records

print("\n--- MISSING TOTALCHARGES RECORDS ---")

print(
    df_clean[df_clean["TotalCharges"].isna()][
        ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)

# STEP 20: Fill missing TotalCharges with zero
# This is based on our investigation of zero-tenure customers.

df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0)

# STEP 21: Verify the result

print("\n--- MISSING VALUES AFTER FILLING ---")
print(df_clean["TotalCharges"].isna().sum())

# STEP 22: Save the cleaned dataset

CLEANED_PATH = PROJECT_ROOT / "data" / "customer_churn_cleaned.csv"

df_clean.to_csv(CLEANED_PATH, index=False)

print("\nCleaned dataset saved successfully!")

# STAGE 6: FEATURE TYPE ANALYSIS

# Identify numerical columns
numerical_columns = df_clean.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns
categorical_columns = df_clean.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\n--- NUMERICAL COLUMNS ---")
print(numerical_columns)

print("\n--- CATEGORICAL COLUMNS ---")
print(categorical_columns)

print("\nNumber of numerical columns:", len(numerical_columns))
print("Number of categorical columns:", len(categorical_columns))
