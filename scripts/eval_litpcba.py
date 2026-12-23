from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_dti.metrics import score_virtual_screening


def run_inference(
    ckpt: Path,
    cohort_dir: Path,
    esm_cache: Path,
    dynamine: Path,
    dest: Path,
    batch_size: int,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    pred_path = dest / "predictions.csv"
    if pred_path.is_file() and pred_path.stat().st_size > 0:
        return pred_path

    cfg = {
        "task_mode": "binary",
        "TRAIN": {
            "BATCH_SIZE": batch_size,
            "MAX_EPOCH": 1,
            "SEED": 6,
            "VALIDATION_SELECTION_METRIC": "auroc_plus_auprc",
            "LR": 1.5e-4,
            "WEIGHT_DECAY": 1.0e-6,
            "lambda_mlm": 1.0,
            "MASK_PROBABILITY": 0.15,
            "TARGET_RANDOM_DROP_RATIO": 0.7,
            "MLM": True,
            "PR_PATH": "pr_f_1280_2000.pkl",
            "SAVE_MODEL": False,
            "SAVE_LAST_EPOCH": False,
            "OUTPUT_DIR": f"litpcba_{dest.name}",
            "QUIET_PROGRESS": True,
            "USE_AMP": False,
        },
        "TEST": {"COLLECT_EMB": False},
    }
    cfg_path = dest / "eval_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        sys.executable, "-u", str(ROOT / "train.py"),
        "--train-config", str(cfg_path),
        "--data", "bindingdb", "--split", "temporal_binary", "--fold", "1", "--task-mode", "binary",
        "--temporal-binary-root", str(cohort_dir),
        "--protein-feature-path", str(esm_cache),
        "--protein-flex-path", str(dynamine),
        "--drug-encoder-backend", "native", "--protein-encoder-backend", "esm2",
        "--no-drug-flex", "--no-protein-flex", "--no-protein-induced-gate", "--no-drug-induced-gate",
        "--no-flex-attention-bias", "--no-flex-calibration", "--no-relation-alignment", "--alignment-target", "none",
        "--predictor-pooling", "protein_attention", "--predictor-head", "interaction_mlp",
        "--predictor-dropout", "0.1",
        "--use-flex-film", "--film-side", "protein", "--film-mode", "scale_shift",
        "--film-flex-encoding", "raw", "--film-hidden-dim", "128",
        "--protein-film-use-protein-flex", "--no-protein-film-use-drug-flex",
        "--film-dropout", "0.3", "--film-gamma-scale", "0.3", "--film-beta-scale", "0.05",
        "--cv-results-file", str(dest / "eval_cv.txt"),
        "--evaluate-checkpoint", str(ckpt),
        "--prediction-export-path", str(pred_path),
    ]
    env = dict(os.environ)
    env["STRUCT_UPGRADE_MODE"] = "none"
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return pred_path


def score_litpcba_predictions(pred_path: Path, test_csv: Path, run_name: str) -> pd.DataFrame:
    labels = pd.read_csv(test_csv, usecols=["drug_id", "pr_id", "Y", "target"]).rename(
        columns={"pr_id": "protein_id"}
    )
    preds = pd.read_csv(pred_path)
    joined = labels.merge(preds, on=["drug_id", "protein_id"], validate="one_to_one")
    if len(joined) != len(labels) or not joined["Y"].eq(joined["label"]).all():
        raise ValueError("Prediction IDs or labels do not match LIT-PCBA cohort.")
    rows = []
    for target, grp in joined.groupby("target"):
        rows.append({"run": run_name, "target": target, **score_virtual_screening(grp)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="LIT-PCBA external virtual screening evaluation.")
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--cohort-dir", type=Path, required=True, help="Directory with train/validation/test.csv")
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--dynamine", type=Path, required=True)
    parser.add_argument("--similarity-csv", type=Path, default=None, help="Optional target sequence identity CSV")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_csv = args.cohort_dir / "test.csv"

    per_target_frames = []
    for idx, ckpt in enumerate(args.checkpoints):
        run_name = ckpt.parent.name or f"run_{idx}"
        pred_path = run_inference(
            ckpt, args.cohort_dir, args.esm_cache, args.dynamine, args.output_dir / run_name, args.batch_size
        )
        df = score_litpcba_predictions(pred_path, test_csv, run_name)
        df.to_csv(args.output_dir / run_name / "per_target.csv", index=False)
        per_target_frames.append(df)
        print(
            f"[DONE] {run_name} | EF1%={df['ef1'].mean():.3f}  BEDROC={df['bedroc'].mean():.4f}  "
            f"Hits@1%={df['hits_at_1pct'].sum():.1f}  AUROC={df['auroc'].mean():.4f}",
            flush=True,
        )

    all_df = pd.concat(per_target_frames, ignore_index=True)
    all_df.to_csv(args.output_dir / "all_runs_per_target.csv", index=False)

    per_run = all_df.groupby("run").agg(
        ef1=("ef1", "mean"),
        bedroc=("bedroc", "mean"),
        auroc=("auroc", "mean"),
        hits_at_1pct=("hits_at_1pct", "sum"),
    )
    summary = {
        k: {
            "mean": float(per_run[k].mean()),
            "std": float(per_run[k].std(ddof=1)) if len(per_run) > 1 else 0.0,
        }
        for k in ("ef1", "bedroc", "hits_at_1pct", "auroc")
    }
    (args.output_dir / "summary_all_targets.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== LIT-PCBA Summary (all retained targets) ===")
    for k, v in summary.items():
        print(f"  {k:14s}: {v['mean']:.4f} +/- {v['std']:.4f}")


if __name__ == "__main__":
    main()
