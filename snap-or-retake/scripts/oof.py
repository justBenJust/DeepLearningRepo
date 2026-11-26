import sys
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(df):
    return float(np.sqrt(np.mean((df["pred"] - df["usability"]) ** 2)))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/oof.py models/<name>")
    files = sorted(Path(sys.argv[1]).glob("*_val.csv"))
    if len(files) != 4:
        sys.exit(f"expected 4 *_val.csv files in {sys.argv[1]}, found {len(files)}")
    parts = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(df):.4f} on {len(df)}")
        parts.append(df)
    pooled = pd.concat(parts, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled):.4f} on {len(pooled)} photographs")


if __name__ == "__main__":
    main()
