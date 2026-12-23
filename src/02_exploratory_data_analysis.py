
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load cleaned dataset
DATA_PATH = PROJECT_ROOT / "data" / "customer_churn_cleaned.csv"
df = pd.read_csv(DATA_PATH)

# Create reports folder if it does not exist
REPORTS_PATH = PROJECT_ROOT / "reports"
REPORTS_PATH.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# GRAPH 1: Customer Churn Distribution

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig(REPORTS_PATH / "01_churn_distribution.png")
plt.show()


# GRAPH 2: Tenure vs Churn

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="tenure")

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.savefig(REPORTS_PATH / "02_tenure_vs_churn.png")
plt.show()


# GRAPH 3: Contract Type vs Churn

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig(REPORTS_PATH / "03_contract_vs_churn.png")
plt.show()


print("EDA completed successfully!")
print("Graphs saved in the reports folder.")
