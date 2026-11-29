import pandas as pd
import os
import glob

folder = "dataset"

files = glob.glob(os.path.join(folder, "*.csv"))

if not files:
    print("No CSV files found!")

else:
    for file in files:
        print("\n" + "=" * 50)
        print("DATASET:", os.path.basename(file))

        try:
            df = pd.read_csv(file, encoding="latin1")

            print("Total Rows and Columns:", df.shape)

            print("Column Names:", df.columns.tolist())

            print("\nFirst 5 Records:")
            print(df.head())

            print("\nMissing Values:")
            print(df.isnull().sum())

        except Exception as e:
            print("Error:", e)
            