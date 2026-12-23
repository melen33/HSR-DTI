from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_dti_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary DTI classification metrics at a fixed probability threshold."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_score, dtype=float)
    yhat = (p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "accuracy": float(accuracy_score(y, yhat)),
        "mcc": float(matthews_corrcoef(y, yhat)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "specificity": spec,
    }


def score_virtual_screening(frame: pd.DataFrame, alpha: float = 80.5) -> dict:
    """Compute tie-aware EF1%, BEDROC (alpha=80.5), Hits@1%, AUROC, and AUPRC."""
    y = frame["label"].to_numpy()
    s = frame["pred_score"].to_numpy()
    n = len(y)
    positives = int(y.sum())
    if not np.isin(y, [0, 1]).all() or not 0 < positives < n or not np.isfinite(s).all():
        raise ValueError("A ranking requires finite scores and both binary classes.")
    ranks = frame.groupby("pred_score", sort=True)["label"].agg(["size", "sum"]).iloc[::-1]
    start = np.r_[0, ranks["size"].cumsum().to_numpy()[:-1]]
    take = max(1, int(np.ceil(0.01 * n)))
    expected_hits = float(np.dot(np.clip(take - start, 0, ranks["size"]), ranks["sum"] / ranks["size"]))
    weights = np.exp(-alpha * np.arange(n) / n)
    prefix = np.r_[0, np.cumsum(weights)]
    active_mass = float(
        np.dot(prefix[start + ranks["size"].to_numpy()] - prefix[start], ranks["sum"] / ranks["size"])
    )
    bound_low = float(weights[-positives:].sum())
    bound_high = float(weights[:positives].sum())
    return {
        "n": int(n),
        "actives": positives,
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "ef1": float(expected_hits / (take * positives / n)),
        "hits_at_1pct": expected_hits,
        "bedroc": float((active_mass - bound_low) / (bound_high - bound_low)),
        "bedroc_alpha": float(alpha),
    }


def eval_displacement_alignment(score_pocket: np.ndarray, log_d_pocket: np.ndarray) -> dict | None:
    """Evaluate within-pocket C-alpha displacement ranking for one complex."""
    finite = np.isfinite(log_d_pocket) & np.isfinite(score_pocket)
    r = score_pocket[finite]
    ld = log_d_pocket[finite]
    if len(r) < 2 or np.ptp(ld) == 0 or np.ptp(r) == 0:
        return None
    d = np.expm1(ld)
    rho = float(spearmanr(r, d).statistic)
    tau = float(kendalltau(r, d).statistic)

    i, j = np.triu_indices(len(d), 1)
    diff_d = d[i] - d[j]
    diff_ld = ld[i] - ld[j]
    diff_r = r[i] - r[j]

    def _pair_acc(mask: np.ndarray, target_diff: np.ndarray) -> float:
        if not mask.any():
            return float("nan")
        corr = (np.sign(target_diff[mask]) == np.sign(diff_r[mask])).astype(float)
        corr[diff_r[mask] == 0] = 0.5
        return float(corr.mean())

    return {
        "spearman": rho,
        "kendall": tau,
        "pair_acc": _pair_acc(np.abs(diff_ld) >= 0.10, diff_ld) * 100.0,
        "large_acc": _pair_acc(np.abs(diff_d) >= 0.50, diff_d) * 100.0,
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial Spearman correlation corr(rank(x), rank(y) | rank(z))."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx = rankdata(x).astype(float)
    ry = rankdata(y).astype(float)
    rz = rankdata(z).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    if np.ptp(rz) == 0:
        denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
        return float(np.dot(rx, ry) / denom) if denom > 0 else float("nan")
    rz -= rz.mean()
    zz = float(np.dot(rz, rz))
    ex = rx - (float(np.dot(rx, rz)) / zz) * rz
    ey = ry - (float(np.dot(ry, rz)) / zz) * rz
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    return float(np.dot(ex, ey) / denom) if denom > 1e-12 else float("nan")
