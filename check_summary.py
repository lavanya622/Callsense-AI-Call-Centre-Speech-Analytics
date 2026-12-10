
import pandas as pd

df = pd.read_csv(
    "data/metainfo.csv",
    sep=";",
    encoding="utf-8-sig",
    engine="python"
)

print("Existing AI Summaries:\n")

for i, summary in enumerate(df["AI Sumary"], start=1):
    print(f"\nCall {i}:")
    print(summary)
    print("-" * 60)