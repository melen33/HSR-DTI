from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_dti.metrics import compute_dti_metrics


def evaluate_file(path: Path, threshold: float) -> dict:
    df = pd.read_csv(path)
    label_col = next(c for c in ("label", "y_true", "Y") if c in df.columns)
    prob_col = next(c for c in ("pred_score", "prob", "y_score", "prediction") if c in df.columns)
    metrics = compute_dti_metrics(df[label_col].to_numpy(), df[prob_col].to_numpy(), threshold=threshold)
    return {"file": str(path), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute fixed-threshold DTI metrics.")
    parser.add_argument("predictions", nargs="+", type=Path, help="One or more prediction CSV files.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold (default: 0.5).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON summary.")
    args = parser.parse_args()

    rows = [evaluate_file(p, args.threshold) for p in args.predictions]
    for r in rows:
        print(
            f"{Path(r['file']).name:32s} | AUROC={r['auroc']:.4f}  AUPRC={r['auprc']:.4f}  "
            f"F1={r['f1']:.4f}  ACC={r['accuracy']:.4f}  MCC={r['mcc']:.4f}"
        )

    summary = {"runs": rows}
    if len(rows) > 1:
        keys = ("auroc", "auprc", "f1", "accuracy", "mcc")
        agg = {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)),
            }
            for k in keys
        }
        summary["summary"] = agg
        print("\nMean +/- SD (ddof=1):")
        print(
            "  "
            + "  ".join(f"{k.upper()}={agg[k]['mean']:.4f}+/-{agg[k]['std']:.4f}" for k in keys)
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
