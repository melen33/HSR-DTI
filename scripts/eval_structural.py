from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conformation_pretraining.dataset import ConformationDataset, make_conformation_collate
from hsr_dti.metrics import eval_displacement_alignment, partial_spearman
from hsr_dti.radial_angular import compute_angular_disp_score, install_radial_angular_patch
from structural_validation import extract_latent_response as elr

NCI_NAMES = ("hydrogen_bond", "hydrophobic", "salt_bridge", "pi_stacking", "any_nci")


def load_nci_labels(nci_dir: Path | None) -> dict[str, dict]:
    if nci_dir is None or not nci_dir.is_dir():
        return {}
    records: dict[str, dict] = {}
    for npz_path in sorted(nci_dir.glob("*.npz")):
        sid = npz_path.stem
        with np.load(npz_path) as data:
            records[sid] = {
                "valid": data["valid"].astype(bool),
                "pocket": data["pocket"].astype(bool),
                "known": data["known"].astype(bool),
                "contact": data["contact"].astype(bool),
            }
    return records


def load_checkpoint_model(ckpt_path: Path, device: torch.device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = payload["model_config"]
    from models.hsr_dti_model import HSRDTI

    model = HSRDTI(model_cfg)
    state = payload["model_state_dict"]
    has_disp_vec = "disp_dir_vec" in state
    model.load_state_dict(state, strict=has_disp_vec)
    model.to(device)
    model.eval()
    return model, has_disp_vec


def evaluate_checkpoint(
    ckpt_path: Path,
    loader: DataLoader,
    nci_records: dict[str, dict],
    device: torch.device,
    use_magnitude_for_disp: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    model, has_disp_vec = load_checkpoint_model(ckpt_path, device)
    use_angular = has_disp_vec and not use_magnitude_for_disp
    w = model.disp_dir_vec.detach() if use_angular else None
    mode_desc = (
        "angular directional score s_i = cos(Delta_h_i, w) "
        "(pass --use-magnitude-for-disp for checkpoints trained without displacement supervision)"
        if use_angular
        else "radial response magnitude r_i = ||Delta_h_i||_2"
    )
    print(f"[INFO] {ckpt_path.parent.name}: displacement ranking uses {mode_desc}", flush=True)

    per_complex_rows = []
    wp_rows = []

    with torch.inference_mode():
        for batch in loader:
            moved = batch.to(device)
            real = moved.model_inputs["protein_mask"]
            valid = real & moved.targets["valid_mask"]
            pocket = valid & moved.targets["pocket_mask"]
            log_disp = moved.targets["log_displacement"]
            _, outputs = elr.extract_model_batch(
                model, moved.model_inputs, real.sum(dim=1).tolist(), return_intermediates=True
            )
            before = outputs["protein_before"]
            after = outputs["protein_after"]
            r_rad = torch.linalg.vector_norm(after - before, dim=-1)
            s_disp = compute_angular_disp_score(before, after, w) if use_angular else r_rad

            r_np = r_rad.cpu().numpy()
            s_np = s_disp.cpu().numpy()
            real_np = real.cpu().numpy().astype(bool)
            valid_np = valid.cpu().numpy().astype(bool)
            pocket_np = pocket.cpu().numpy().astype(bool)
            ld_np = log_disp.cpu().numpy()
            fl_np = moved.model_inputs["protein_flex"].squeeze(-1).cpu().numpy()

            for b_idx, sid in enumerate(batch.sample_ids):
                r_all = r_np[b_idx]
                s_all = s_np[b_idx]
                rm = real_np[b_idx]
                vm = valid_np[b_idx]
                pm = pocket_np[b_idx]
                bm = vm & ~pm
                ld_all = ld_np[b_idx]
                fl_all = fl_np[b_idx]

                row = {"checkpoint": ckpt_path.name, "sample_id": sid}
                if pm.any() and bm.any():
                    gap = float(r_all[pm].mean() - r_all[bm].mean())
                    row["gap"] = gap
                    row["dominance"] = float(gap > 0)

                if pm.sum() >= 2:
                    d_rec = eval_displacement_alignment(s_all[pm], ld_all[pm])
                    if d_rec is not None:
                        row.update(d_rec)
                if pm.sum() >= 4:
                    row["partial_spearman_dynamine"] = partial_spearman(
                        s_all[pm], np.expm1(ld_all[pm]), fl_all[pm]
                    )

                rec = nci_records.get(sid)
                if rec is not None:
                    scores_real = r_all[rm]
                    n_real = len(scores_real)
                    res_idx = np.arange(n_real, dtype=int)
                    pocket_rec = rec["pocket"][:n_real] & rec["valid"][:n_real]
                    known_rec = rec["known"][:n_real]
                    contact_rec = rec["contact"][:n_real]
                    for col, nci in enumerate(NCI_NAMES):
                        keep_wp = pocket_rec & known_rec[:, col]
                        y_wp = contact_rec[keep_wp, col]
                        if y_wp.any() and not y_wp.all():
                            sc_wp = scores_real[keep_wp]
                            top_k = max(1, int(np.ceil(0.20 * len(y_wp))))
                            top = np.lexsort((res_idx[keep_wp], -sc_wp))[:top_k]
                            hits = int(y_wp[top].sum())
                            auc_val = float(roc_auc_score(y_wp, sc_wp))
                            ef_val = float((hits / float(top_k)) / float(y_wp.mean()))
                            wp_rows.append({"nci": nci, "auroc": auc_val, "ef20": ef_val})
                            if nci == "any_nci":
                                row["any_nci_auroc"] = auc_val
                                row["any_nci_ef20"] = ef_val

                per_complex_rows.append(row)

    del model
    torch.cuda.empty_cache()

    pc_df = pd.DataFrame(per_complex_rows)
    wp_df = (
        pd.DataFrame(wp_rows).groupby("nci").agg(auroc=("auroc", "mean"), ef20=("ef20", "mean")).reset_index()
        if wp_rows
        else pd.DataFrame(columns=["nci", "auroc", "ef20"])
    )

    summary = {
        "checkpoint": str(ckpt_path),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_complexes": int(len(pc_df)),
        "pocket_dominance_pct": float(pc_df["dominance"].mean() * 100.0),
        "spearman": float(pc_df["spearman"].mean()),
        "partial_spearman_dynamine": float(pc_df["partial_spearman_dynamine"].mean()),
        "pair_acc_pct": float(pc_df["pair_acc"].mean()),
        "large_acc_pct": float(pc_df["large_acc"].mean()),
    }
    if not wp_df.empty and (wp_df["nci"] == "any_nci").any():
        any_row = wp_df.loc[wp_df["nci"] == "any_nci"].iloc[0]
        summary["nci_auroc"] = float(any_row["auroc"])
        summary["nci_ef20"] = float(any_row["ef20"])
    return summary, pc_df, wp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out structural validation for HSR-DTI.")
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True, help="Held-out structure_cohort.csv")
    parser.add_argument("--apo-processed", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--dynamine", type=Path, required=True)
    parser.add_argument("--ntabs", type=Path, required=True)
    parser.add_argument("--nci-dir", type=Path, default=None, help="Directory of per-complex PLIP .npz labels")
    parser.add_argument("--tokenizer-path", type=Path, default=ROOT / "models/drug/molformer")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--use-magnitude-for-disp",
        action="store_true",
        help=(
            "Evaluate within-pocket displacement ranking with radial magnitude r_i instead of "
            "directional score s_i (required for ablation checkpoints trained without displacement "
            "supervision, which still store an untrained disp_dir_vec parameter)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    install_radial_angular_patch(0.30, 10.0, True, 10.0)
    elr.configure_deterministic_inference(6)

    dataset = ConformationDataset(
        args.cohort, args.apo_processed, args.esm_cache, args.dynamine, args.ntabs
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_path), trust_remote_code=True, local_files_only=True
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=make_conformation_collate(tokenizer))
    nci_records = load_nci_labels(args.nci_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    summaries = []
    nci_frames = []
    for ckpt in args.checkpoints:
        s, pc_df, wp_df = evaluate_checkpoint(
            ckpt, loader, nci_records, device, use_magnitude_for_disp=args.use_magnitude_for_disp
        )
        summaries.append(s)
        if not wp_df.empty:
            wp_df["checkpoint"] = ckpt.name
            nci_frames.append(wp_df)
        print(
            f"[DONE] {ckpt.parent.name} ({s['elapsed_sec']}s) | "
            f"Dom={s['pocket_dominance_pct']:.2f}%  Sp={s['spearman']:+.3f}  "
            f"Part|DM={s['partial_spearman_dynamine']:+.3f}  "
            f"PairAcc={s['pair_acc_pct']:.2f}%  LargeAcc={s['large_acc_pct']:.2f}%",
            flush=True,
        )

    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(args.output_dir / "structural_summary_by_seed.csv", index=False)
    if nci_frames:
        pd.concat(nci_frames, ignore_index=True).to_csv(args.output_dir / "nci_by_seed.csv", index=False)

    if len(sum_df) > 1:
        agg = {}
        for col in ("pocket_dominance_pct", "nci_auroc", "nci_ef20", "spearman", "partial_spearman_dynamine", "pair_acc_pct", "large_acc_pct"):
            if col in sum_df.columns:
                agg[col] = {"mean": float(sum_df[col].mean()), "std": float(sum_df[col].std(ddof=1))}
        (args.output_dir / "structural_summary_mean_std.json").write_text(json.dumps(agg, indent=2) + "\n")
        print("\n=== Mean +/- SD across checkpoints ===")
        for k, v in agg.items():
            print(f"  {k:28s}: {v['mean']:.4f} +/- {v['std']:.4f}")


if __name__ == "__main__":
    main()
