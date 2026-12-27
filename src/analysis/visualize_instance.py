"""Qualitative visualization of native XAI method outputs on a single instance."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_dilation

from ..methods import METHOD_ORDER
from .extraction import extract_visual_output, load_method_pkl
from .metrics import save_figure


def _diverging_norm(arr: np.ndarray) -> TwoSlopeNorm:
    vmax = float(np.nanmax(np.abs(arr))) if arr.size else 1.0
    if vmax <= 0 or not np.isfinite(vmax):
        vmax = 1e-6
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def _draw_gt(ax, locs: list[list[float]]) -> None:
    for x0, y0, x1, y1 in locs:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.0, edgecolor="#00ff00", facecolor="none"))


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color=(255, 50, 50), alpha: float = 0.40) -> np.ndarray:
    out = img.astype(float).copy()
    m = np.asarray(mask, dtype=bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * np.array(color, dtype=float)
    border = binary_dilation(m) & ~m
    out[border] = color
    return np.clip(out, 0, 255).astype(np.uint8)


def _word_barplot(ax, words: list[str], scores: list[float], title: str, xlabel: str = "score") -> None:
    y = np.arange(len(words))
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in scores]
    ax.barh(y, scores, color=colors, alpha=0.85)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(words, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def visualize_full_instance(
    pkl_root: Path,
    output_dir: Path,
    sample_id: int = 3,
    methods: list[str] | None = None,
) -> None:
    """Generate qualitative figures (original + selected/available XAI methods) for `sample_id`."""
    selected = set(methods) if methods else set(METHOD_ORDER)
    out_dir = output_dir / f"instance_ID{sample_id:02d}"
    d_ref = None
    for method in [m for m in METHOD_ORDER if m in selected] + METHOD_ORDER:
        d_ref = load_method_pkl(pkl_root, method, sample_id)
        if d_ref is not None:
            break
    if d_ref is None:
        raise FileNotFoundError(f"No PKL found for instance {sample_id} in {pkl_root}")

    gi = d_ref["global_inputs"]
    img = gi["image_np"]
    locs = gi["sample_visual_locations"]
    options = gi["options"]
    probs0 = np.asarray(gi["probs0"], dtype=float)
    pred_idx = int(gi["pred_idx"])

    # 00 - Original image + GT + predicted probability distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3]})
    axes[0].imshow(img)
    _draw_gt(axes[0], locs)
    axes[0].set_title(f"Instance ID={sample_id} — Original X-ray + GT (green)")
    axes[0].axis("off")

    y = np.arange(len(options))
    cols = ["#d62728" if i == pred_idx else "#4c72b0" for i in range(len(options))]
    axes[1].barh(y, probs0, color=cols, alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(options, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("MedGemma predicted probability")
    axes[1].set_title(f"GT: {gi['gt']} | Pred: {options[pred_idx]}")
    fig.tight_layout()
    save_figure(fig, out_dir, "00_original_GT")

    # 01 - LIME
    d = load_method_pkl(pkl_root, "LIME", sample_id) if "LIME" in selected else None
    if d is not None:
        m, _ = extract_visual_output("LIME", d)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.imshow(_overlay_mask(img, m))
        _draw_gt(ax, locs)
        ax.set_title(f"LIME — Visual explanation (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "01_LIME_visual")

        as_list = d["text_explanation_data"]["as_list"]
        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        _word_barplot(ax, [w for w, _ in as_list], [float(v) for _, v in as_list], f"LIME — Textual attributions (ID={sample_id})", "LIME weight")
        fig.tight_layout()
        save_figure(fig, out_dir, "01_LIME_textual")

        mr = d["multimodal_results"]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.bar(["p_full", "p_no_V", "p_no_T", "p_none"], [mr["p_full"], mr["p_no_v"], mr["p_no_t"], mr["p_none"]], color="#1f77b4", alpha=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("p(predicted class)")
        ax.set_title(f"LIME — Multimodal ablation (ID={sample_id})")
        fig.tight_layout()
        save_figure(fig, out_dir, "01_LIME_multimodal")

    # 02 - Anchors
    d = load_method_pkl(pkl_root, "Anchors", sample_id) if "Anchors" in selected else None
    if d is not None:
        m, _ = extract_visual_output("Anchors", d)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.imshow(_overlay_mask(img, m, color=(255, 140, 0)))
        _draw_gt(ax, locs)
        ax.set_title(f"Anchors — Visual anchor (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "02_Anchors_visual")

        at = d["anchor_text_data"]
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.axis("off")
        ax.text(0.02, 0.65, f"Question: {gi['question']}", fontsize=9, wrap=True)
        ax.text(
            0.02, 0.30,
            f"Textual anchor: {', '.join(at['anchor_words']) or '(empty)'}\nPrecision={at['precision']:.2f} | Coverage={at['coverage']:.2f}",
            fontsize=10, fontweight="bold", bbox=dict(facecolor="#fff3cd", edgecolor="#ff7f0e"),
        )
        ax.set_title(f"Anchors — Textual rule (ID={sample_id})")
        save_figure(fig, out_dir, "02_Anchors_textual")

        if "multimodal_results" in d:
            mr = d["multimodal_results"]
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            ax.bar(
                ["p_full", "p_no_V", "p_no_T", "p_none"],
                [mr["p_full"], mr["p_no_v"], mr["p_no_t"], mr["p_none"]],
                color="#ff7f0e", alpha=0.8,
            )
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("p(predicted class)")
            ax.set_title(f"Anchors — Anchor-removal stability (ID={sample_id})")
            fig.tight_layout()
            save_figure(fig, out_dir, "02_Anchors_multimodal")
        else:
            ai = d["anchor_image_data"]
            p_orig = float(gi["probs0"][int(gi["pred_idx"])])
            vals = [p_orig, float(ai["precision"]), float(at["precision"])]
            labels = [
                "Original\nProb.",
                f"Visual Anchor\n(cov={ai['coverage']:.2f})",
                f"Text Anchor\n(cov={at['coverage']:.2f})",
            ]
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            bars = ax.bar(labels, vals, color=["#4c72b0", "#ff7f0e", "#dd8452"], alpha=0.85)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Probability / Anchor Precision")
            ax.set_title(f"Anchors — Visual vs. textual confidence (ID={sample_id})")
            fig.tight_layout()
            save_figure(fig, out_dir, "02_Anchors_multimodal")

    # 03 - MMCE
    d = load_method_pkl(pkl_root, "MMCE", sample_id) if "MMCE" in selected else None
    if d is not None:
        cd = d["counterfactual_data"]
        m, _ = extract_visual_output("MMCE", d)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
        axes[0].imshow(_overlay_mask(img, m))
        _draw_gt(axes[0], locs)
        axes[0].set_title("Removed superpixels + GT")
        axes[0].axis("off")
        axes[1].imshow(cd["cf_image"])
        _draw_gt(axes[1], locs)
        axes[1].set_title("Counterfactual image")
        axes[1].axis("off")
        fig.suptitle(f"MMCE — Visual counterfactual (ID={sample_id})")
        fig.tight_layout()
        save_figure(fig, out_dir, "03_MMCE_visual")

        ti = cd["text_impacts"]
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _word_barplot(ax, [w for w, _ in ti], [float(v) for _, v in ti], f"MMCE — Textual impact (ID={sample_id})", "delta p(target)")
        fig.tight_layout()
        save_figure(fig, out_dir, "03_MMCE_textual")

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        x = np.arange(len(options))
        w_bar = 0.26
        ax.bar(x - w_bar, probs0, w_bar, label="Original")
        ax.bar(x, cd["cf_probs_vis"], w_bar, label="Visual CF")
        ax.bar(x + w_bar, cd["cf_probs_txt"], w_bar, label="Textual CF")
        ax.set_xticks(x)
        ax.set_xticklabels(options, rotation=25, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("probability")
        ax.set_title(f"MMCE — Counterfactual probability comparison (ID={sample_id})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(fig, out_dir, "03_MMCE_multimodal")

    # 04 - SHAP
    d = load_method_pkl(pkl_root, "SHAP", sample_id) if "SHAP" in selected else None
    if d is not None:
        _, sm = extract_visual_output("SHAP", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_diverging_norm(sm), alpha=0.65)
        _draw_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"SHAP — Visual attributions (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "04_SHAP_visual")

        sv_t = np.asarray(d["shap_values_text"], dtype=float).flatten()
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _word_barplot(ax, d["text_words"], sv_t.tolist(), f"SHAP — Textual attributions (ID={sample_id})", "Shapley value")
        fig.tight_layout()
        save_figure(fig, out_dir, "04_SHAP_textual")

        mr = d["multimodal_results"]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.bar(["p_full", "p_no_V", "p_no_T"], [mr["p_full"], mr["p_no_v"], mr["p_no_t"]], color="#d62728", alpha=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("p(predicted class)")
        ax.set_title(f"SHAP — Multimodal ablation (ID={sample_id})")
        fig.tight_layout()
        save_figure(fig, out_dir, "04_SHAP_multimodal")

    # 05 - MultiSHAP
    d = load_method_pkl(pkl_root, "MultiSHAP", sample_id) if "MultiSHAP" in selected else None
    if d is not None:
        _, sm = extract_visual_output("MultiSHAP", d)
        ic = np.asarray(d["iccs_matrix"], dtype=float)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_diverging_norm(sm), alpha=0.65)
        _draw_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"MultiSHAP — Visual marginal (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "05_MultiSHAP_visual")

        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _word_barplot(ax, d["words"], ic.mean(axis=0).tolist(), f"MultiSHAP — Textual marginal (ID={sample_id})", "mean I_CCS")
        fig.tight_layout()
        save_figure(fig, out_dir, "05_MultiSHAP_textual")

        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        im = ax.imshow(ic, cmap="RdBu_r", norm=_diverging_norm(ic), aspect="auto")
        ax.set_xticks(range(len(d["words"])))
        ax.set_xticklabels(d["words"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("visual patch index")
        ax.set_title(f"MultiSHAP — Cross-modal I_CCS matrix (ID={sample_id})")
        ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        save_figure(fig, out_dir, "05_MultiSHAP_multimodal")

    # 06 - MM-SHAP
    d = load_method_pkl(pkl_root, "MM-SHAP", sample_id) if "MM-SHAP" in selected else None
    if d is not None:
        _, sm = extract_visual_output("MM-SHAP", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(sm, cmap="RdBu_r", norm=_diverging_norm(sm), alpha=0.65)
        _draw_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"MM-SHAP — Visual attributions (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "06_MM-SHAP_visual")

        arr_t = np.asarray(d["sv_txt"], dtype=float)
        sv_t = arr_t[0, :, pred_idx] if arr_t.ndim == 3 else np.ravel(arr_t)
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        _word_barplot(ax, d["txt_words"], sv_t.tolist(), f"MM-SHAP — Textual attributions (ID={sample_id})", "Shapley value")
        fig.tight_layout()
        save_figure(fig, out_dir, "06_MM-SHAP_textual")

        perc = d["modality_importance"]["perc"]
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.bar(["Image", "Text"], [perc["image_rx"], perc["text_query"]], color=["#8c564b", "#1f77b4"], alpha=0.85)
        ax.set_ylim(0, 105)
        ax.set_ylabel("relative share (%)")
        ax.set_title(f"MM-SHAP — Modality importance (ID={sample_id})")
        fig.tight_layout()
        save_figure(fig, out_dir, "06_MM-SHAP_multimodal")

    # 07 - RISE
    d = load_method_pkl(pkl_root, "RISE", sample_id) if "RISE" in selected else None
    if d is not None:
        _, hm = extract_visual_output("RISE", d)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img)
        im = ax.imshow(hm, cmap="jet", alpha=0.45)
        _draw_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"RISE — Saliency map (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "07_RISE_visual")

        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        xs = np.linspace(0, 1, len(d["del_probabilities"]))
        ax.plot(xs, d["del_probabilities"], label=f"Deletion (AUC={d['auc_del']:.3f})", color="#d62728")
        ax.plot(xs, d["ins_probabilities"], label=f"Insertion (AUC={d['auc_ins']:.3f})", color="#2ca02c")
        ax.set_xlabel("fraction of perturbed pixels")
        ax.set_ylabel("p(predicted class)")
        ax.set_title(f"RISE — Deletion/Insertion curves (ID={sample_id})")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, out_dir, "07_RISE_fidelity_ablation")

    # 08 - DIME
    d = load_method_pkl(pkl_root, "DIME", sample_id) if "DIME" in selected else None
    if d is not None:
        seg = d["segments"]
        hm_mi = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(d["i_mi"]):
            hm_mi[seg == i] = float(v)
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.imshow(img, alpha=0.55)
        im = ax.imshow(hm_mi, cmap="viridis", alpha=0.65)
        _draw_gt(ax, locs)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"DIME — Visual multimodal interaction MI (ID={sample_id})")
        ax.axis("off")
        save_figure(fig, out_dir, "08_DIME_visual")

        fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
        x_w = np.arange(len(d["words"]))
        axes[0].bar(x_w, d["t_uc"], color="darkorange", alpha=0.85)
        axes[0].set_title("DIME — Text UC (unimodal contribution)")
        axes[1].bar(x_w, d["t_mi"], color="forestgreen", alpha=0.85)
        axes[1].set_title("DIME — Text MI (multimodal interaction)")
        axes[1].set_xticks(x_w)
        axes[1].set_xticklabels(d["words"], rotation=40, ha="right", fontsize=8)
        fig.tight_layout()
        save_figure(fig, out_dir, "08_DIME_textual")

        fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0))
        axes[0].bar(["Visual UC", "Visual MI"], [np.mean(np.abs(d["i_uc"])), np.mean(np.abs(d["i_mi"]))], color=["darkorange", "forestgreen"], alpha=0.85)
        axes[0].set_title("Visual scale (mean |val|)")
        axes[1].bar(["Textual UC", "Textual MI"], [np.mean(np.abs(d["t_uc"])), np.mean(np.abs(d["t_mi"]))], color=["darkorange", "forestgreen"], alpha=0.85)
        axes[1].set_title("Textual scale (mean |val|)")
        fig.suptitle(f"DIME — UC vs MI on separate scales (ID={sample_id})")
        fig.tight_layout()
        save_figure(fig, out_dir, "08_DIME_multimodal")
