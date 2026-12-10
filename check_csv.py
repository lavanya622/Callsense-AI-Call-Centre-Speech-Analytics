
file_path = r"data\metainfo.csv"

with open(file_path, "r", encoding="utf-8-sig") as file:
    for i in range(10):
        line = file.readline()
        if not line:
            break
        print(f"Line {i+1}: {line!r}")
