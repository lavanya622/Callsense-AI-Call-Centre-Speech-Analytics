
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/files")

print("DATASET INSPECTION")
print("-" * 40)

if not DATA_DIR.exists():
    print("data/files folder not found!")
else:
    files = [f for f in DATA_DIR.rglob("*") if f.is_file()]

    print("Total files:", len(files))

    extensions = Counter(
        f.suffix.lower() or "no extension"
        for f in files
    )

    print("\nFile types:")
    for ext, count in extensions.items():
        print(ext, ":", count)

    print("\nFirst 20 files:")
    for file in files[:20]:
        print(file)
