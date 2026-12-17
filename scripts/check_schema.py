import sys
import pandas as pd

MAX_UNIQUE = 12
MAX_VALUE_LEN = 20

def main(path: str) -> None:
    df = pd.read_csv(path, low_memory=False)
    print(f"file: {path}")
    print(f"rows: {len(df)}, columns: {df.shape[1]}")
    print()
    for col in df.columns:
        s = df[col]
        n_unique = s.nunique(dropna=True)
        n_missing = int(s.isna().sum())
        line = f"- {col}  [{s.dtype}]  unique={n_unique}  missing={n_missing}"
        values = s.dropna().astype(str)
        longest = values.str.len().max() if len(values) else 0
        if n_unique <= MAX_UNIQUE and longest <= MAX_VALUE_LEN:
            counts = s.value_counts(dropna=False).sort_index()
            line += "  counts: " + ", ".join(f"{k}={v}" for k, v in counts.items())
        print(line)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/check_schema.py path/to/labels.csv")
    main(sys.argv[1])
