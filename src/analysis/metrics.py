"""Spatial metrics, non-parametric statistical tests, and export utilities."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def spatial_metrics(mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float | bool]:
    """Compute Precision, Recall, IoU, Coverage, and expected random IoU (exact pixel union)."""
    m = np.asarray(mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    n_tot = m.size
    n_m = int(m.sum())
    n_g = int(g.sum())
    empty = (n_m == 0)

    inter = int((m & g).sum())
    union = n_m + n_g - inter
    c = n_m / n_tot
    gt_frac = n_g / n_tot
    denom_rand = c + gt_frac - c * gt_frac
    iou_random = (c * gt_frac / denom_rand) if denom_rand > 0 else 0.0

    iou = (inter / union) if (not empty and union > 0) else 0.0
    precision = (inter / n_m) if not empty else np.nan
    recall = (inter / n_g) if (not empty and n_g > 0) else 0.0

    return {
        "empty": empty,
        "coverage": c,
        "gt_area": gt_frac,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "iou_random": iou_random,
        "iou_excess": (iou - iou_random) if not empty else np.nan,
    }


def top_q_mask(score_map: np.ndarray, q: float = 0.10, max_tie_tol: float = 0.05) -> tuple[np.ndarray, float, bool]:
    """Build the binary mask of the top-q% pixels by continuous visual score.
    Flags `excessive_ties=True` when threshold ties distort the selected area beyond `max_tie_tol`."""
    arr = np.asarray(score_map, dtype=float)
    if np.all(arr == arr.flat[0]):
        return np.zeros_like(arr, dtype=bool), 0.0, True
    threshold = float(np.percentile(arr, 100.0 * (1.0 - q)))
    mask = arr >= threshold
    q_eff = float(mask.mean())
    excessive_ties = abs(q_eff - q) > max_tie_tol
    return mask, q_eff, excessive_ties


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (c - h, c + h)


def bootstrap_ci(values, stat=np.mean, n_boot: int = 5000, seed: int = 12345) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval."""
    x = np.asarray(pd.Series(values, dtype=float).dropna(), dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    est = stat(x[idx], axis=1)
    return tuple(np.percentile(est, [2.5, 97.5]))


def holm_correction(p_values) -> np.ndarray:
    """Sequential Holm-Bonferroni correction for multiple hypothesis testing."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(running_max, 1.0)
    return adj


def mann_whitney_cliff(a, b) -> dict[str, float | int]:
    """Two-sided Mann-Whitney U test and Cliff's delta (positive when group a > group b)."""
    sa = pd.Series(a, dtype=float).dropna()
    sb = pd.Series(b, dtype=float).dropna()
    if len(sa) < 3 or len(sb) < 3:
        return {
            "N_a": len(sa), "N_b": len(sb),
            "Mean_a": sa.mean() if len(sa) else np.nan,
            "Mean_b": sb.mean() if len(sb) else np.nan,
            "Median_a": sa.median() if len(sa) else np.nan,
            "Median_b": sb.median() if len(sb) else np.nan,
            "Cliffs_delta": np.nan, "p_value": np.nan,
        }
    u = stats.mannwhitneyu(sa, sb, alternative="two-sided")
    cd = 2.0 * u.statistic / (len(sa) * len(sb)) - 1.0
    return {
        "N_a": len(sa), "N_b": len(sb),
        "Mean_a": float(sa.mean()), "Mean_b": float(sb.mean()),
        "Median_a": float(sa.median()), "Median_b": float(sb.median()),
        "Cliffs_delta": float(cd), "p_value": float(u.pvalue),
    }


def paired_wilcoxon(x, y) -> dict[str, float | int]:
    """Paired Wilcoxon signed-rank test with rank-biserial correlation."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    d = (df["x"] - df["y"]).values
    nz = d[d != 0]
    if len(nz) < 6:
        return {"N_paired": len(df), "Median_diff": np.nan, "rank_biserial": np.nan, "p_value": np.nan}
    w = stats.wilcoxon(nz)
    ranks = stats.rankdata(np.abs(nz))
    rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    return {
        "N_paired": len(df),
        "Median_diff": float(np.median(d)),
        "rank_biserial": rb,
        "p_value": float(w.pvalue),
    }


def save_table(df: pd.DataFrame, table_dir: Path, name: str, nd: int = 3) -> pd.DataFrame:
    """Save a DataFrame as UTF-8 CSV inside `table_dir`."""
    table_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(table_dir / f"{name}.csv", index=False, encoding="utf-8", float_format=f"%.{nd + 2}g")
    return df


def save_figure(fig: plt.Figure, chart_dir: Path, name: str) -> None:
    """Save a Matplotlib figure as both 300-dpi PNG and vector PDF."""
    chart_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_dir / f"{name}.png", bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(chart_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
