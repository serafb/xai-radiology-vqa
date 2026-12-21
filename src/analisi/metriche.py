"""Metriche spaziali, test statistici non parametrici e utility di esportazione."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def metriche_spaziali(maschera: np.ndarray, maschera_gt: np.ndarray) -> dict[str, float | bool]:
    """Calcola Precision, Recall, IoU, Coverage e IoU attesa per caso (unione pixel)."""
    m = np.asarray(maschera, dtype=bool)
    g = np.asarray(maschera_gt, dtype=bool)
    n_tot = m.size
    n_m = int(m.sum())
    n_g = int(g.sum())
    vuota = (n_m == 0)

    inter = int((m & g).sum())
    unione = n_m + n_g - inter
    c = n_m / n_tot
    gt_frac = n_g / n_tot
    denom_caso = c + gt_frac - c * gt_frac
    iou_caso = (c * gt_frac / denom_caso) if denom_caso > 0 else 0.0

    iou = (inter / unione) if (not vuota and unione > 0) else 0.0
    precision = (inter / n_m) if not vuota else np.nan
    recall = (inter / n_g) if (not vuota and n_g > 0) else 0.0

    return {
        "vuota": vuota,
        "coverage": c,
        "area_gt": gt_frac,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "iou_caso": iou_caso,
        "iou_eccesso": (iou - iou_caso) if not vuota else np.nan,
    }


def maschera_top_q(score_map: np.ndarray, q: float = 0.10, max_tie_tol: float = 0.05) -> tuple[np.ndarray, float, bool]:
    """Costruisce la maschera binaria dei top-q% pixel per score continuo.
    Segnala `ties_eccessivi=True` se i pareggi sulla soglia deformano l'area oltre `max_tie_tol`."""
    arr = np.asarray(score_map, dtype=float)
    soglia = float(np.percentile(arr, 100.0 * (1.0 - q)))
    maschera = arr >= soglia
    if np.all(arr == arr.flat[0]):
        return np.zeros_like(arr, dtype=bool), 0.0, True
    q_eff = float(maschera.mean())
    ties_eccessivi = abs(q_eff - q) > max_tie_tol
    return maschera, q_eff, ties_eccessivi


def ic_wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervallo di confidenza di Wilson al 95% per una proporzione k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (c - h, c + h)


def ic_bootstrap(valori, stat=np.mean, n_boot: int = 5000, seed: int = 12345) -> tuple[float, float]:
    """Intervallo di confidenza bootstrap percentile al 95%."""
    x = np.asarray(pd.Series(valori, dtype=float).dropna(), dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    stima = stat(x[idx], axis=1)
    return tuple(np.percentile(stima, [2.5, 97.5]))


def correzione_holm(p_values) -> np.ndarray:
    """Procedura sequenziale di Holm per il controllo del tasso di falsi positivi."""
    p = np.asarray(p_values, dtype=float)
    ordine = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(ordine):
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(running_max, 1.0)
    return adj


def mann_whitney_cliff(a, b) -> dict[str, float | int]:
    """Test U di Mann-Whitney a due code e delta di Cliff (positivo se gruppo a > gruppo b)."""
    sa = pd.Series(a, dtype=float).dropna()
    sb = pd.Series(b, dtype=float).dropna()
    if len(sa) < 3 or len(sb) < 3:
        return {
            "N_a": len(sa), "N_b": len(sb),
            "Media_a": sa.mean() if len(sa) else np.nan,
            "Media_b": sb.mean() if len(sb) else np.nan,
            "Mediana_a": sa.median() if len(sa) else np.nan,
            "Mediana_b": sb.median() if len(sb) else np.nan,
            "Cliffs_delta": np.nan, "p_value": np.nan,
        }
    u = stats.mannwhitneyu(sa, sb, alternative="two-sided")
    cd = 2.0 * u.statistic / (len(sa) * len(sb)) - 1.0
    return {
        "N_a": len(sa), "N_b": len(sb),
        "Media_a": float(sa.mean()), "Media_b": float(sb.mean()),
        "Mediana_a": float(sa.median()), "Mediana_b": float(sb.median()),
        "Cliffs_delta": float(cd), "p_value": float(u.pvalue),
    }


def wilcoxon_appaiato(x, y) -> dict[str, float | int]:
    """Test dei ranghi con segno di Wilcoxon appaiato con correlazione rango-biseriale."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    d = (df["x"] - df["y"]).values
    nz = d[d != 0]
    if len(nz) < 6:
        return {"N_appaiate": len(df), "Differenza_mediana": np.nan, "rank_biserial": np.nan, "p_value": np.nan}
    w = stats.wilcoxon(nz)
    ranks = stats.rankdata(np.abs(nz))
    rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    return {
        "N_appaiate": len(df),
        "Differenza_mediana": float(np.median(d)),
        "rank_biserial": rb,
        "p_value": float(w.pvalue),
    }


def salva_tabella(df: pd.DataFrame, cartella_tab: Path, nome: str, nd: int = 3) -> pd.DataFrame:
    """Salva la tabella in formato CSV (UTF-8) dentro cartella_tab."""
    cartella_tab.mkdir(parents=True, exist_ok=True)
    df.to_csv(cartella_tab / f"{nome}.csv", index=False, encoding="utf-8", float_format=f"%.{nd + 2}g")
    return df


def salva_figura(fig: plt.Figure, cartella_grafici: Path, nome: str) -> None:
    """Salva la figura sia in PNG (300 dpi) sia in PDF vettoriale."""
    cartella_grafici.mkdir(parents=True, exist_ok=True)
    fig.savefig(cartella_grafici / f"{nome}.png", bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(cartella_grafici / f"{nome}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
