import pandas as pd
csv_filename = "diabetes_prediction_dataset.csv"

try:
    df_check = pd.read_csv(csv_filename)
    print(f"--- Checking columns in: {csv_filename} ---")
    print("Columns found:", df_check.columns.tolist())
    print("\nFirst 3 rows:")
    print(df_check.head(3))
except FileNotFoundError:
    print(f"ERROR: '{csv_filename}' not found in the current directory.")
except Exception as e:
    print(f"An error occurred while reading the CSV: {e}")