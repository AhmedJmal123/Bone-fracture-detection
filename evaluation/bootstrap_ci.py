from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def _metrics(y, s, thr):
    p = s >= thr
    tp = np.sum(p & (y == 1)); fp = np.sum(p & (y == 0)); fn = np.sum(~p & (y == 1)); tn = np.sum(~p & (y == 0))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else np.nan
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    return {"f1": f1, "sensitivity": sens, "specificity": spec, "roc_auc": auc}


def bootstrap(y, s, thr, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [_metrics(y[i], s[i], thr) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    df = pd.DataFrame(draws)
    point = _metrics(y, s, thr)
    return {k: (point[k], np.nanpercentile(df[k], 2.5), np.nanpercentile(df[k], 97.5)) for k in point}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    rows = []
    sources = [(mp.parent.parent.name, mp.parent / f"{args.split}_scores.csv",
                json.loads(mp.read_text())["selection"]["image_threshold"])
               for mp in sorted(RESULTS.glob("exp*/eval/metrics.json"))]
    for mp in sorted(RESULTS.glob("classifier_*/metrics.json")):
        sources.append((mp.parent.name, mp.parent / f"{args.split}_scores.csv",
                        json.loads(mp.read_text()).get("image_threshold", 0.5)))
    for name, path, thr in sources:
        if not path.exists():
            continue
        d = pd.read_csv(path)
        ci = bootstrap(d.label.to_numpy().astype(int), d.score.to_numpy(float), thr)
        rows.append({"model": name, **{f"{k}": round(v[0], 3) for k, v in ci.items()},
                     **{f"{k}_ci": f"[{v[1]:.3f}, {v[2]:.3f}]" for k, v in ci.items()}})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"bootstrap_{args.split}.csv", index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
