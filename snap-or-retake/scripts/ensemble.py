"""The (weighted) mean of several runs: their pooled out-of-fold RMSE and one submission.

python scripts/ensemble.py --runs models/resnet18_1024 models/convnext_tiny_768 \
    --subs submissions/resnet18_1024.csv submissions/convnext_tiny_768.csv \
    --out submissions/ensemble.csv [--weights 0.25 0.75]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def oof(run):
    files = sorted(Path(run).glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"expected 4 *_val.csv files in {run}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["eval_ok"] == 1].set_index("image_id")[["usability", "pred"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--subs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weights", nargs="+", type=float)
    a = p.parse_args()
    if len(a.runs) != len(a.subs) or len(a.runs) < 2:
        raise SystemExit("give at least two runs, and one submission per run")
    w = np.array(a.weights if a.weights else [1.0] * len(a.runs))
    if len(w) != len(a.runs) or (w < 0).any() or w.sum() == 0:
        raise SystemExit("give one non-negative weight per run")
    w = w / w.sum()

    vals = [oof(r) for r in a.runs]
    ids = vals[0].index
    for r, v in zip(a.runs, vals, strict=True):
        if set(v.index) != set(ids):
            raise SystemExit(f"{r} has other validation photographs than {a.runs[0]}")
        print(f"{r}: out-of-fold RMSE {rmse(v['pred'], v['usability']):.4f}")
    y = vals[0].loc[ids, "usability"]
    mean = np.average([v.loc[ids, "pred"] for v in vals], axis=0, weights=w)
    print(f"ensemble of {len(vals)}, weights {np.round(w, 3).tolist()}: out-of-fold RMSE {rmse(mean, y):.4f} on {len(ids)} photographs")

    subs = [pd.read_csv(s).set_index("image_id")["usability"] for s in a.subs]
    for s, sub in zip(a.subs, subs, strict=True):
        if set(sub.index) != set(subs[0].index):
            raise SystemExit(f"{s} has other test photographs than {a.subs[0]}")
    ens = pd.concat([s.loc[subs[0].index] for s in subs], axis=1).mul(w, axis=1).sum(axis=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ens.rename("usability").reset_index().to_csv(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
