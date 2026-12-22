"""Visualizzazione degli output nativi dei singoli metodi su una medesima istanza."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_dilation

from ..metodi import ORDINE_METODI
from .estrazione import carica_pkl_metodo, estrai_output_visuale
from .metriche import salva_figura


def _norm_divergente(arr: np.ndarray) -> TwoSlopeNorm:
    vmax = float(np.nanmax(np.abs(arr))) if arr.size else 1.0
    if vmax <= 0 or not np.isfinite(vmax):
        vmax = 1e-6
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def _disegna_gt(ax, locs: list[list[float]]) -> None:
    for x0, y0, x1, y1 in locs:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.0, edgecolor="#00ff00", facecolor="none"))


def _overlay_maschera(img: np.ndarray, mask: np.ndarray, colore=(255, 50, 50), alpha: float = 0.40) -> np.ndarray:
    out = img.astype(float).copy()
    m = np.asarray(mask, dtype=bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * np.array(colore, dtype=float)
    bordo = binary_dilation(m) & ~m
    out[bordo] = colore
    return np.clip(out, 0, 255).astype(np.uint8)


def _barplot_parole(ax, parole: list[str], score: list[float], titolo: str, xlabel: str = "score") -> None:
    y = np.arange(len(parole))
    colori = ["#d62728" if v >= 0 else "#1f77b4" for v in score]
    ax.barh(y, score, color=colori, alpha=0.85)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(parole, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(titolo)


def visualizza_istanza_completa(root_pkl: Path, cartella_output: Path, sample_id: int = 3) -> None:
    """Genera le figure (originale + 8 metodi) sull'istanza `sample_id`."""
    out_dir = cartella_output / f"istanza_ID{sample_id:02d}"
    d_ref = None
    for metodo in ORDINE_METODI:
        d_ref = carica_pkl_metodo(root_pkl, metodo, sample_id)
        if d_ref is not None:
            break
    if d_ref is None:
        raise FileNotFoundError(f"Nessun PKL trovato per l'istanza {sample_id} in {root_pkl}")

    gi = d_ref["global_inputs"]
    img = gi["image_np"]
    locs = gi["sample_visual_locations"]
    options = gi["options"]
    probs0 = np.asarray(gi["probs0"], dtype=float)
    pred_idx = int(gi["pred_idx"])

    # 00 - Immagine originale + GT + distribuzione probabilita'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3]})
    axes[0].imshow(img)
    _disegna_gt(axes[0], locs)
    axes[0].set_title(f"Istanza ID={sample_id} — Radiografia originale + GT (verde)")
    axes[0].axis("off")

    y = np.arange(len(options))
    cols = ["#d62728" if i == pred_idx else "#4c72b0" for i in range(len(options))]
    axes[1].barh(y, probs0, color=cols, alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(options, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("probabilità predetta da MedGemma")
    axes[1].set_title(f"GT: {gi['gt']} | Pred: {options[pred_idx]}")
    fig.tight_layout()
    salva_figura(fig, out_dir, "00_originale_GT")

    # 01 - LIME
    d = carica_pkl_metodo(root_pkl, "LIME", sample_id)
    if d is not None:
        m, hm = estrai_output_visuale("LIME", d)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.imshow(_overlay_maschera(img, m))
        _disegna_gt(ax, locs)
        ax.set_title(f"LIME — Output visuale (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "01_LIME_visivo")

        as_list = d["text_explanation_data"]["as_list"]
        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        _barplot_parole(ax, [w for w, _ in as_list], [float(v) for _, v in as_list], f"LIME — Output testuale (ID={sample_id})", "peso LIME")
        fig.tight_layout()
        salva_figura(fig, out_dir, "01_LIME_testuale")

        mr = d["multimodal_results"]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.bar(["p_full", "p_no_V", "p_no_T", "p_none"], [mr["p_full"], mr["p_no_v"], mr["p_no_t"], mr["p_none"]], color="#1f77b4", alpha=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("p(classe predetta)")
        ax.set_title(f"LIME — Ablazione multimodale (ID={sample_id})")
        fig.tight_layout()
        salva_figura(fig, out_dir, "01_LIME_multimodale")

    # 02 - Anchors
    d = carica_pkl_metodo(root_pkl, "Anchors", sample_id)
    if d is not None:
        m, _ = estrai_output_visuale("Anchors", d)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.imshow(_overlay_maschera(img, m, colore=(255, 140, 0)))
        _disegna_gt(ax, locs)
        ax.set_title(f"Anchors — Ancora visuale (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "02_Anchors_visivo")

        at = d["anchor_text_data"]
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.axis("off")
        ax.text(0.02, 0.65, f"Domanda: {gi['question']}", fontsize=9, wrap=True)
        ax.text(0.02, 0.30, f"Ancora testuale: {', '.join(at['anchor_words']) or '(vuota)'}\nPrecision={at['precision']:.2f} | Coverage={at['coverage']:.2f}",
                fontsize=10, fontweight="bold", bbox=dict(facecolor="#fff3cd", edgecolor="#ff7f0e"))
        ax.set_title(f"Anchors — Regola testuale (ID={sample_id})")
        salva_figura(fig, out_dir, "02_Anchors_testuale")

    # 03 - MMCE
    d = carica_pkl_metodo(root_pkl, "MMCE", sample_id)
    if d is not None:
        cd = d["counterfactual_data"]
        m, _ = estrai_output_visuale("MMCE", d)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
        axes[0].imshow(_overlay_maschera(img, m))
        _disegna_gt(axes[0], locs)
        axes[0].set_title("Superpixel rimossi + GT")
        axes[0].axis("off")
        axes[1].imshow(cd["cf_image"])
        _disegna_gt(axes[1], locs)
        axes[1].set_title("Immagine controfattuale")
        axes[1].axis("off")
        fig.suptitle(f"MMCE — Output visuale controfattuale (ID={sample_id})")
        fig.tight_layout()
        salva_figura(fig, out_dir, "03_MMCE_visivo")

        ti = cd["text_impacts"]
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _barplot_parole(ax, [w for w, _ in ti], [float(v) for _, v in ti], f"MMCE — Impatto testuale (ID={sample_id})", "delta p(target)")
        fig.tight_layout()
        salva_figura(fig, out_dir, "03_MMCE_testuale")

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        x = np.arange(len(options))
        w_bar = 0.26
        ax.bar(x - w_bar, probs0, w_bar, label="Originale")
        ax.bar(x, cd["cf_probs_vis"], w_bar, label="CF Visuale")
        ax.bar(x + w_bar, cd["cf_probs_txt"], w_bar, label="CF Testuale")
        ax.set_xticks(x)
        ax.set_xticklabels(options, rotation=25, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("probabilità")
        ax.set_title(f"MMCE — Confronto probabilità controfattuali (ID={sample_id})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        salva_figura(fig, out_dir, "03_MMCE_multimodale")

    # 04 - SHAP
    d = carica_pkl_metodo(root_pkl, "SHAP", sample_id)
    if d is not None:
        _, sm = estrai_output_visuale("SHAP", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_norm_divergente(sm), alpha=0.65)
        _disegna_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"SHAP — Attribuzioni visuali (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "04_SHAP_visivo")

        sv_t = np.asarray(d["shap_values_text"], dtype=float).flatten()
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _barplot_parole(ax, d["text_words"], sv_t.tolist(), f"SHAP — Attribuzioni testuali (ID={sample_id})", "valore Shapley")
        fig.tight_layout()
        salva_figura(fig, out_dir, "04_SHAP_testuale")

        mr = d["multimodal_results"]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.bar(["p_full", "p_no_V", "p_no_T"], [mr["p_full"], mr["p_no_v"], mr["p_no_t"]], color="#d62728", alpha=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("p(classe predetta)")
        ax.set_title(f"SHAP — Ablazione multimodale (ID={sample_id})")
        fig.tight_layout()
        salva_figura(fig, out_dir, "04_SHAP_multimodale")

    # 05 - MultiSHAP
    d = carica_pkl_metodo(root_pkl, "MultiSHAP", sample_id)
    if d is not None:
        _, sm = estrai_output_visuale("MultiSHAP", d)
        ic = np.asarray(d["iccs_matrix"], dtype=float)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_norm_divergente(sm), alpha=0.65)
        _disegna_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"MultiSHAP — Marginale visuale (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "05_MultiSHAP_visivo")

        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _barplot_parole(ax, d["words"], ic.mean(axis=0).tolist(), f"MultiSHAP — Marginale testuale (ID={sample_id})", "I_CCS medio")
        fig.tight_layout()
        salva_figura(fig, out_dir, "05_MultiSHAP_testuale")

        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        im = ax.imshow(ic, cmap="RdBu_r", norm=_norm_divergente(ic), aspect="auto")
        ax.set_xticks(range(len(d["words"])))
        ax.set_xticklabels(d["words"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("indice patch visuale")
        ax.set_title(f"MultiSHAP — Matrice interazioni I_CCS (ID={sample_id})")
        ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        salva_figura(fig, out_dir, "05_MultiSHAP_multimodale")

    # 06 - MM-SHAP
    d = carica_pkl_metodo(root_pkl, "MM-SHAP", sample_id)
    if d is not None:
        _, sm = estrai_output_visuale("MM-SHAP", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_norm_divergente(sm), alpha=0.65)
        _disegna_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"MM-SHAP — Attribuzioni visuali (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "06_MM-SHAP_visivo")

        arr_t = np.asarray(d["sv_txt"], dtype=float)
        sv_t = arr_t[0, :, pred_idx] if arr_t.ndim == 3 else np.ravel(arr_t)
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _barplot_parole(ax, d["txt_words"], sv_t.tolist(), f"MM-SHAP — Attribuzioni testuali (ID={sample_id})", "valore Shapley")
        fig.tight_layout()
        salva_figura(fig, out_dir, "06_MM-SHAP_testuale")

        perc = d["modality_importance"]["perc"]
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.bar(["Immagine", "Testo"], [perc["image_rx"], perc["text_query"]], color=["#8c564b", "#1f77b4"], alpha=0.85)
        ax.set_ylim(0, 105)
        ax.set_ylabel("quota relativa (%)")
        ax.set_title(f"MM-SHAP — Peso relativo modalità (ID={sample_id})")
        fig.tight_layout()
        salva_figura(fig, out_dir, "06_MM-SHAP_multimodale")

    # 07 - RISE
    d = carica_pkl_metodo(root_pkl, "RISE", sample_id)
    if d is not None:
        _, hm = estrai_output_visuale("RISE", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img)
        im = ax.imshow(hm, cmap="jet", alpha=0.45)
        _disegna_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"RISE — Mappa di salienza (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "07_RISE_visivo")

        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        xs = np.linspace(0, 1, len(d["del_probabilities"]))
        ax.plot(xs, d["del_probabilities"], label=f"Deletion (AUC={d['auc_del']:.3f})", color="#d62728")
        ax.plot(xs, d["ins_probabilities"], label=f"Insertion (AUC={d['auc_ins']:.3f})", color="#2ca02c")
        ax.set_xlabel("frazione pixel perturbati")
        ax.set_ylabel("p(classe predetta)")
        ax.set_title(f"RISE — Curve Deletion/Insertion (ID={sample_id})")
        ax.legend()
        fig.tight_layout()
        salva_figura(fig, out_dir, "07_RISE_fedelta_ablazione")

    # 08 - DIME
    d = carica_pkl_metodo(root_pkl, "DIME", sample_id)
    if d is not None:
        seg = d["segments"]
        hm_mi = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(d["i_mi"]):
            hm_mi[seg == i] = float(v)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(hm_mi, cmap="viridis", alpha=0.65)
        _disegna_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"DIME — Interazione multimodale MI visuale (ID={sample_id})")
        ax.axis("off")
        salva_figura(fig, out_dir, "08_DIME_visivo")

        fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
        x_w = np.arange(len(d["words"]))
        axes[0].bar(x_w, d["t_uc"], color="darkorange", alpha=0.85)
        axes[0].set_title("DIME — Testo UC (contributo unimodale)")
        axes[1].bar(x_w, d["t_mi"], color="forestgreen", alpha=0.85)
        axes[1].set_title("DIME — Testo MI (interazione multimodale)")
        axes[1].set_xticks(x_w)
        axes[1].set_xticklabels(d["words"], rotation=40, ha="right", fontsize=8)
        fig.tight_layout()
        salva_figura(fig, out_dir, "08_DIME_testuale")

        fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0))
        axes[0].bar(["UC visivo", "MI visivo"], [np.mean(np.abs(d["i_uc"])), np.mean(np.abs(d["i_mi"]))], color=["darkorange", "forestgreen"], alpha=0.85)
        axes[0].set_title("Scala visuale (|media|)")
        axes[1].bar(["UC testuale", "MI testuale"], [np.mean(np.abs(d["t_uc"])), np.mean(np.abs(d["t_mi"]))], color=["darkorange", "forestgreen"], alpha=0.85)
        axes[1].set_title("Scala testuale (|media|)")
        fig.suptitle(f"DIME — Confronto UC vs MI su scale separate (ID={sample_id})")
        fig.tight_layout()
        salva_figura(fig, out_dir, "08_DIME_multimodale")
