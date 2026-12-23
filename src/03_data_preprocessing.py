
import pandas as pd
from pathlib import Path

# Locate project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load cleaned dataset
DATA_PATH = PROJECT_ROOT / "data" / "customer_churn_cleaned.csv"
df = pd.read_csv(DATA_PATH)

# STEP 1: Remove customerID
df = df.drop(columns=["customerID"])

# STEP 2: Separate input features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

print("\n--- INPUT FEATURES ---")
print(X.head())

print("\n--- TARGET VARIABLE ---")
print(y.head())

print("\nInput shape:", X.shape)
print("Target shape:", y.shape)

# STEP 3: Convert target into numerical values
y = y.map({"No": 0, "Yes": 1})

print("\n--- ENCODED TARGET ---")
print(y.head())

print("\nTarget values:")
print(y.value_counts())

# STEP 4: One-Hot Encoding

# Identify categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\n--- CATEGORICAL COLUMNS ---")
print(categorical_columns)

# Convert categorical columns into numerical columns
X_encoded = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("\n--- ENCODED DATA ---")
print(X_encoded.head())

print("\nOriginal input shape:", X.shape)
print("Encoded input shape:", X_encoded.shape)

print("\n--- DATA TYPES AFTER ENCODING ---")
print(X_encoded.dtypes.value_counts())

# Check for missing values
print("\n--- MISSING VALUES ---")
print(X_encoded.isna().sum().sum())

# STEP 5: Train-Test Split

from sklearn.model_selection import train_test_split

# Divide dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- TRAINING AND TESTING DATA ---")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Check churn distribution
print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True))
