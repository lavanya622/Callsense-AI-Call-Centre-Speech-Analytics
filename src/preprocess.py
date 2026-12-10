
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/files/elliptic_bitcoin_dataset")

features = pd.read_csv(DATA_DIR / "elliptic_txs_features.csv", header=None)
edges = pd.read_csv(DATA_DIR / "elliptic_txs_edgelist.csv")
classes = pd.read_csv(DATA_DIR / "elliptic_txs_classes.csv")

print("Features shape:", features.shape)
print("Edges shape:", edges.shape)
print("Classes shape:", classes.shape)

print("\nDataset loaded successfully!")
