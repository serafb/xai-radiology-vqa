"""Extraction of visual, textual, multimodal outputs and timings from serialized PKL files."""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import gt_mask_from_boxes
from ..methods import CONTINUOUS_METHODS, METHOD_ORDER, METHOD_REGISTRY
from .metrics import spatial_metrics, top_q_mask

# Alternative folder/CSV names supported for backward compatibility with older runs
ALT_METHOD_DIRS = {
    "MMCE": ["03-MMCE", "03-Minimal Multimodal Counterfactual Perturbation"],
}
ALT_TIMING_CSVS = {
    "MMCE": ["mmce_execution_times.csv", "conterfactual_expl_execution_times.csv"],
}


def find_method_dir(pkl_root: Path, method: str) -> Path:
    """Locate the subfolder containing PKL outputs for a given XAI method."""
    subfolder = METHOD_REGISTRY[method][0]
    for candidate in [subfolder] + ALT_METHOD_DIRS.get(method, []):
        p = pkl_root / candidate
        if p.exists():
            return p
    return pkl_root / subfolder


def load_method_pkl(pkl_root: Path, method: str, index: int) -> dict | None:
    """Load the serialized PKL file for a specific method and instance index."""
    pattern = METHOD_REGISTRY[method][1]
    p = find_method_dir(pkl_root, method) / pattern.format(i=index)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def extract_visual_output(method: str, d: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (native_binary_mask, continuous_score_map_or_None) for the method.

    For MM-SHAP, explicitly selects the predicted class `sv_img[0, :, pred_idx]`.
    """
    gi = d["global_inputs"]
    img = gi["image_np"]
    h, w = img.shape[:2]
    pred_idx = int(gi["pred_idx"])

    if method == "LIME":
        return (np.asarray(d["image_mask_pos"]) > 0), np.asarray(d["image_heatmap"], dtype=float)

    if method == "Anchors":
        seg = d["anchor_image_data"]["segments"]
        ids = d["anchor_image_data"]["anchor_segment_ids"]
        return np.isin(seg, ids), None

    if method == "MMCE":
        cd = d["counterfactual_data"]
        return np.isin(cd["segments"], cd["cf_ids"]), None

    if method == "SHAP":
        seg = d["segments"]
        vals = np.asarray(
            d["shap_values_visual"][0] if isinstance(d["shap_values_visual"], list) else d["shap_values_visual"],
            dtype=float,
        ).flatten()
        sm = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(vals):
            sm[seg == i] = v
        return (sm > 0), sm

    if method == "MultiSHAP":
        ic = np.asarray(d["iccs_matrix"], dtype=float)
        nb = int(d["config"]["num_grid_blocks"])
        patch_scores = ic.mean(axis=1)
        pw, ph = w // nb, h // nb
        sm = np.zeros((h, w), dtype=float)
        k = 0
        for r in range(nb):
            for c in range(nb):
                sm[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = patch_scores[k]
                k += 1
        return (sm > 0), sm

    if method == "MM-SHAP":
        segs = d["segments"]
        arr = np.asarray(d["sv_img"], dtype=float)
        cls_vals = arr[0, :, pred_idx] if (arr.ndim == 3 and arr.shape[-1] > pred_idx) else np.ravel(arr)
        sm = np.zeros(segs.shape, dtype=float)
        for i, v in enumerate(cls_vals):
            sm[segs == i] = v
        return (sm > 0), sm

    if method == "RISE":
        return np.asarray(d["impact_mask"], dtype=bool), np.asarray(d["rise_heatmap"], dtype=float)

    if method == "DIME":
        seg = d["segments"]
        i_mi = np.asarray(d["i_mi"], dtype=float)
        threshold = float(np.mean(i_mi) + 0.8 * np.std(i_mi))
        sm = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(i_mi):
            sm[seg == i] = v
        return (sm > threshold), sm

    raise ValueError(f"Unknown XAI method: {method}")


def _clean_token(word: str) -> str:
    return re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", str(word)).lower()


def extract_text_attributions(method: str, d: dict) -> list[tuple[str, str, float]]:
    """Return a list of (stream, cleaned_token, score) tuples for the method."""
    pred_idx = int(d["global_inputs"]["pred_idx"])
    rows: list[tuple[str, str, float]] = []

    if method == "LIME":
        for tok, weight in d["text_explanation_data"]["as_list"]:
            rows.append(("LIME", _clean_token(tok), float(weight)))
    elif method == "SHAP":
        vals = np.asarray(d["shap_values_text"], dtype=float).flatten()
        for tok, v in zip(d["text_words"], vals):
            rows.append(("SHAP", _clean_token(tok), float(v)))
    elif method == "MultiSHAP":
        vals = np.asarray(d["iccs_matrix"], dtype=float).mean(axis=0)
        for tok, v in zip(d["words"], vals):
            rows.append(("MultiSHAP", _clean_token(tok), float(v)))
    elif method == "MM-SHAP":
        arr = np.asarray(d["sv_txt"], dtype=float)
        vals = arr[0, :, pred_idx] if (arr.ndim == 3 and arr.shape[-1] > pred_idx) else np.ravel(arr)
        for tok, v in zip(d["txt_words"], vals):
            rows.append(("MM-SHAP", _clean_token(tok), float(v)))
    elif method == "MMCE":
        for tok, diff in d["counterfactual_data"]["text_impacts"]:
            rows.append(("MMCE", _clean_token(tok), float(diff)))
    elif method == "DIME":
        for tok, v_uc, v_mi in zip(d["words"], d["t_uc"], d["t_mi"]):
            t = _clean_token(tok)
            rows.append(("DIME UC", t, float(v_uc)))
            rows.append(("DIME MI", t, float(v_mi)))
    return [(s, t, v) for s, t, v in rows if t != ""]


def extract_all_data(
    pkl_root: Path,
    n_instances: int = 78,
    gt_exclusion_threshold: float = 0.50,
    q_top: float = 0.10,
) -> dict:
    """Extract all tabular structures and visual masks needed for evaluation and comparison."""
    instance_rows = []
    visual_rows = []
    topq_rows = []
    text_rows = []
    multimodal_rows = []
    specific_rows = []

    native_masks: dict[str, dict[int, np.ndarray]] = {m: {} for m in METHOD_ORDER}
    topq_masks: dict[str, dict[int, np.ndarray]] = {m: {} for m in CONTINUOUS_METHODS}
    topq_ties: set[tuple[str, int]] = set()

    for idx in range(n_instances):
        d_ref = None
        for method in METHOD_ORDER:
            d_ref = load_method_pkl(pkl_root, method, idx)
            if d_ref is not None:
                break
        if d_ref is None:
            continue

        gi = d_ref["global_inputs"]
        img = gi["image_np"]
        h, w = img.shape[:2]
        gt_mask = gt_mask_from_boxes((h, w), gi["sample_visual_locations"])
        gt_area = float(gt_mask.mean())
        probs0 = np.asarray(gi["probs0"], dtype=float)
        pred_idx = int(gi["pred_idx"])
        gt_idx = gi["options"].index(gi["gt"])
        correct = (pred_idx == gt_idx)
        analyzed = (gt_area <= gt_exclusion_threshold)

        instance_rows.append({
            "Sample_Index": idx,
            "Question": gi["question"],
            "N_options": len(gi["options"]),
            "Correct_answer": gi["gt"],
            "Predicted_answer": gi["options"][pred_idx],
            "Correct": correct,
            "p_pred": float(probs0[pred_idx]),
            "p_gt": float(probs0[gt_idx]),
            "GT_area": gt_area,
            "Analyzed": analyzed,
        })

        for method in METHOD_ORDER:
            d = load_method_pkl(pkl_root, method, idx)
            if d is None:
                continue

            mask_nat, score_map = extract_visual_output(method, d)
            native_masks[method][idx] = mask_nat
            met_nat = spatial_metrics(mask_nat, gt_mask)
            visual_rows.append({"Sample_Index": idx, "Method": method, **met_nat})

            if method in CONTINUOUS_METHODS and score_map is not None:
                m_q, q_eff, ties_bad = top_q_mask(score_map, q=q_top)
                topq_masks[method][idx] = m_q
                if ties_bad:
                    topq_ties.add((method, idx))
                met_q = spatial_metrics(m_q, gt_mask)
                topq_rows.append({
                    "Sample_Index": idx, "Method": method, "q_nominal": q_top,
                    "q_effective": q_eff, "excessive_ties": ties_bad, **met_q,
                })

            for stream, tok, sc in extract_text_attributions(method, d):
                text_rows.append({"Sample_Index": idx, "Stream": stream, "Token": tok, "Score": sc})

            # Multimodal quantities and method-specific metrics
            if method == "LIME":
                mr = d["multimodal_results"]
                p_f = float(mr["p_full"])
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "LIME",
                    "vis_reliance": p_f - float(mr["p_no_v"]),
                    "txt_reliance": p_f - float(mr["p_no_t"]),
                    "synergy": p_f - float(mr["p_no_v"]) - float(mr["p_no_t"]) + float(mr["p_none"]),
                    "p_full": p_f,
                })
            elif method == "SHAP":
                mr = d["multimodal_results"]
                p_f = float(mr["p_full"])
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "SHAP",
                    "vis_reliance": p_f - float(mr["p_no_v"]),
                    "txt_reliance": p_f - float(mr["p_no_t"]),
                    "p_full": p_f,
                })
            elif method == "MM-SHAP":
                mi = d["modality_importance"]
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "MM-SHAP",
                    "perc_img": float(mi["perc"]["image_rx"]),
                    "perc_txt": float(mi["perc"]["text_query"]),
                    "sum_img": float(mi["sum"]["image_rx"]),
                    "sum_txt": float(mi["sum"]["text_query"]),
                })
            elif method == "MultiSHAP":
                ic = np.asarray(d["iccs_matrix"], dtype=float)
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "MultiSHAP",
                    "iccs_mean": float(ic.mean()),
                    "iccs_abs_mean": float(np.abs(ic).mean()),
                })
            elif method == "MMCE":
                cd = d["counterfactual_data"]
                p_vis = np.asarray(cd["cf_probs_vis"], dtype=float)
                p_txt = np.asarray(cd["cf_probs_txt"], dtype=float)
                n_seg_tot = len(np.unique(cd["segments"]))
                n_words_tot = max(len(gi["question"].split()), 1)
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "MMCE",
                    "flip_vis": int(np.argmax(p_vis)) != pred_idx,
                    "flip_vis_to_target": int(np.argmax(p_vis)) == int(cd["target_idx"]),
                    "flip_txt": int(np.argmax(p_txt)) != pred_idx,
                    "flip_txt_to_target": int(np.argmax(p_txt)) == int(cd["target_idx"]),
                    "frac_sp_removed": len(cd["cf_ids"]) / max(n_seg_tot, 1),
                    "frac_pixels_modified": float(mask_nat.mean()),
                    "n_words_removed": len(cd["removed_words"]),
                    "frac_words_removed": len(cd["removed_words"]) / n_words_tot,
                })
            elif method == "DIME":
                multimodal_rows.append({
                    "Sample_Index": idx, "Method": "DIME",
                    "mean_i_uc": float(np.mean(d["i_uc"])),
                    "mean_i_mi": float(np.mean(d["i_mi"])),
                    "mean_t_uc": float(np.mean(d["t_uc"])),
                    "mean_t_mi": float(np.mean(d["t_mi"])),
                })
            elif method == "RISE":
                specific_rows.append({
                    "Sample_Index": idx, "Method": "RISE",
                    "auc_del": float(d["auc_del"]),
                    "auc_ins": float(d["auc_ins"]),
                    "flip": int(d["new_pred_idx"]) != pred_idx,
                })
            elif method == "Anchors":
                ai, at = d["anchor_image_data"], d["anchor_text_data"]
                specific_rows.append({
                    "Sample_Index": idx, "Method": "Anchors",
                    "img_n_segments": len(ai["anchor_segment_ids"]),
                    "img_precision": float(ai["precision"]),
                    "img_coverage": float(ai["coverage"]),
                    "txt_n_words": len(at["anchor_words"]),
                    "txt_precision": float(at["precision"]),
                    "txt_coverage": float(at["coverage"]),
                })

    # Execution timings from per-method CSV logs (if present)
    timing_dfs = []
    for method in METHOD_ORDER:
        method_dir = find_method_dir(pkl_root, method)
        csv_candidates = [METHOD_REGISTRY[method][2]] + ALT_TIMING_CSVS.get(method, [])
        for csv_name in csv_candidates:
            p_csv = method_dir / csv_name
            if p_csv.exists():
                df_t = pd.read_csv(p_csv)
                if "sample_index" in df_t.columns and "elapsed_seconds" in df_t.columns:
                    df_t = df_t[["sample_index", "elapsed_seconds"]].rename(columns={"sample_index": "Sample_Index"})
                    df_t["Method"] = method
                    timing_dfs.append(df_t)
                break
    df_timings = pd.concat(timing_dfs, ignore_index=True) if timing_dfs else pd.DataFrame(columns=["Sample_Index", "elapsed_seconds", "Method"])

    return {
        "instances": pd.DataFrame(instance_rows),
        "visual": pd.DataFrame(visual_rows),
        "topq": pd.DataFrame(topq_rows),
        "text": pd.DataFrame(text_rows),
        "multimodal": pd.DataFrame(multimodal_rows),
        "specific": pd.DataFrame(specific_rows),
        "timings": df_timings,
        "native_masks": native_masks,
        "topq_masks": topq_masks,
        "topq_ties": topq_ties,
    }
