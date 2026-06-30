import pandas as pd
import os

print("Downloading dataset...")

# URL to the popular Kaggle Loan Prediction dataset hosted on GitHub
url = "https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv"

# pandas reads the CSV directly from the internet
df = pd.read_csv(url)

# Define the path where we want to save it (inside the 'data' folder)
dataset_path = os.path.join("data", "loan.csv")

# Save the dataset to our local folder so we have it offline
df.to_csv(dataset_path, index=False)

print(f"Dataset saved successfully at: {dataset_path}")
print("-" * 30)

# DATA EXPLORATION
print("Data Exploration:")
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")
print("\nFirst 5 rows of our data:")
print(df.head())