
import pandas as pd

csv_path = "data/files/metainfo.csv"

try:
    df = pd.read_csv(
        csv_path,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    print("\nDATASET INFORMATION")
    print("-" * 40)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Rows:")
    print(df.head().to_string())

    print("\nMissing Values:")
    print(df.isnull().sum())

except Exception as e:
    print("Error:", e)