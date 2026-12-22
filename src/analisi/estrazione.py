"""Estrazione dai file PKL degli output visuali, testuali, multimodali e dei tempi."""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import maschera_gt_da_box
from ..metodi import METODI_CONTINUI, ORDINE_METODI, REGISTRO_METODI
from .metriche import maschera_top_q, metriche_spaziali

# Cartelle alternative supportate per compatibilita' con run precedenti
CARTELLE_ALTERNATIVE = {
    "MMCE": ["03-MMCE", "03-Minimal Multimodal Counterfactual Perturbation"],
}
CSV_TEMPI_ALTERNATIVI = {
    "MMCE": ["mmce_execution_times.csv", "conterfactual_expl_execution_times.csv"],
}


def trova_cartella_metodo(root_pkl: Path, metodo: str) -> Path:
    """Individua la cartella contenente i PKL di un metodo."""
    sottocartella = REGISTRO_METODI[metodo][0]
    for cand in [sottocartella] + CARTELLE_ALTERNATIVE.get(metodo, []):
        p = root_pkl / cand
        if p.exists():
            return p
    return root_pkl / sottocartella


def carica_pkl_metodo(root_pkl: Path, metodo: str, indice: int) -> dict | None:
    """Carica in sola lettura il file PKL di una specifica istanza."""
    pattern = REGISTRO_METODI[metodo][1]
    p = trova_cartella_metodo(root_pkl, metodo) / pattern.format(i=indice)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def estrai_output_visuale(metodo: str, d: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Restituisce (maschera_binaria_nativa, mappa_score_continua_o_None) per il metodo.

    Per MM-SHAP seleziona esplicitamente la classe predetta `sv_img[0, :, pred_idx]`.
    """
    gi = d["global_inputs"]
    img = gi["image_np"]
    h, w = img.shape[:2]
    pred_idx = int(gi["pred_idx"])

    if metodo == "LIME":
        return (np.asarray(d["image_mask_pos"]) > 0), np.asarray(d["image_heatmap"], dtype=float)

    if metodo == "Anchors":
        seg = d["anchor_image_data"]["segments"]
        ids = d["anchor_image_data"]["anchor_segment_ids"]
        return np.isin(seg, ids), None

    if metodo == "MMCE":
        cd = d["counterfactual_data"]
        return np.isin(cd["segments"], cd["cf_ids"]), None

    if metodo == "SHAP":
        seg = d["segments"]
        vals = np.asarray(
            d["shap_values_visual"][0] if isinstance(d["shap_values_visual"], list) else d["shap_values_visual"],
            dtype=float,
        ).flatten()
        sm = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(vals):
            sm[seg == i] = v
        return (sm > 0), sm

    if metodo == "MultiSHAP":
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

    if metodo == "MM-SHAP":
        segs = d["segments"]
        arr = np.asarray(d["sv_img"], dtype=float)
        cls_vals = arr[0, :, pred_idx] if (arr.ndim == 3 and arr.shape[-1] > pred_idx) else np.ravel(arr)
        sm = np.zeros(segs.shape, dtype=float)
        for i, v in enumerate(cls_vals):
            sm[segs == i] = v
        return (sm > 0), sm

    if metodo == "RISE":
        return np.asarray(d["impact_mask"], dtype=bool), np.asarray(d["rise_heatmap"], dtype=float)

    if metodo == "DIME":
        seg = d["segments"]
        i_mi = np.asarray(d["i_mi"], dtype=float)
        soglia = float(np.mean(i_mi) + 0.8 * np.std(i_mi))
        sm = np.zeros(seg.shape, dtype=float)
        for i, v in enumerate(i_mi):
            sm[seg == i] = v
        return (sm > soglia), sm

    raise ValueError(f"Metodo non riconosciuto: {metodo}")


def _pulisci_token(parola: str) -> str:
    return re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", str(parola)).lower()


def estrai_attribuzioni_testo(metodo: str, d: dict) -> list[tuple[str, str, float]]:
    """Restituisce lista di (stream, token_pulito, score) per il metodo."""
    pred_idx = int(d["global_inputs"]["pred_idx"])
    righe: list[tuple[str, str, float]] = []

    if metodo == "LIME":
        for tok, peso in d["text_explanation_data"]["as_list"]:
            righe.append(("LIME", _pulisci_token(tok), float(peso)))
    elif metodo == "SHAP":
        vals = np.asarray(d["shap_values_text"], dtype=float).flatten()
        for tok, v in zip(d["text_words"], vals):
            righe.append(("SHAP", _pulisci_token(tok), float(v)))
    elif metodo == "MultiSHAP":
        vals = np.asarray(d["iccs_matrix"], dtype=float).mean(axis=0)
        for tok, v in zip(d["words"], vals):
            righe.append(("MultiSHAP", _pulisci_token(tok), float(v)))
    elif metodo == "MM-SHAP":
        arr = np.asarray(d["sv_txt"], dtype=float)
        vals = arr[0, :, pred_idx] if (arr.ndim == 3 and arr.shape[-1] > pred_idx) else np.ravel(arr)
        for tok, v in zip(d["txt_words"], vals):
            righe.append(("MM-SHAP", _pulisci_token(tok), float(v)))
    elif metodo == "MMCE":
        for tok, diff in d["counterfactual_data"]["text_impacts"]:
            righe.append(("MMCE", _pulisci_token(tok), float(diff)))
    elif metodo == "DIME":
        for tok, v_uc, v_mi in zip(d["words"], d["t_uc"], d["t_mi"]):
            t = _pulisci_token(tok)
            righe.append(("DIME UC", t, float(v_uc)))
            righe.append(("DIME MI", t, float(v_mi)))
    return [(s, t, v) for s, t, v in righe if t != ""]


def estrai_tutti_i_dati(
    root_pkl: Path,
    n_istanze: int = 78,
    soglia_esclusione_gt: float = 0.50,
    q_top: float = 0.10,
) -> dict:
    """Estrae tutte le strutture tabellari e le maschere necessarie alla valutazione e al confronto."""
    righe_istanze = []
    righe_visive = []
    righe_topq = []
    righe_testo = []
    righe_multi = []
    righe_spec = []

    maschere_native: dict[str, dict[int, np.ndarray]] = {m: {} for m in ORDINE_METODI}
    maschere_topq: dict[str, dict[int, np.ndarray]] = {m: {} for m in METODI_CONTINUI}
    ties_topq: set[tuple[str, int]] = set()

    for idx in range(n_istanze):
        d_ref = None
        for metodo in ORDINE_METODI:
            d_ref = carica_pkl_metodo(root_pkl, metodo, idx)
            if d_ref is not None:
                break
        if d_ref is None:
            continue
        gi = d_ref["global_inputs"]
        img = gi["image_np"]
        h, w = img.shape[:2]
        gt_mask = maschera_gt_da_box((h, w), gi["sample_visual_locations"])
        area_gt = float(gt_mask.mean())
        probs0 = np.asarray(gi["probs0"], dtype=float)
        pred_idx = int(gi["pred_idx"])
        gt_idx = gi["options"].index(gi["gt"])
        corretta = (pred_idx == gt_idx)
        analizzata = (area_gt <= soglia_esclusione_gt)

        righe_istanze.append({
            "Sample_Index": idx,
            "Domanda": gi["question"],
            "N_opzioni": len(gi["options"]),
            "Risposta_corretta": gi["gt"],
            "Risposta_predetta": gi["options"][pred_idx],
            "Corretta": corretta,
            "p_pred": float(probs0[pred_idx]),
            "p_gt": float(probs0[gt_idx]),
            "Area_GT": area_gt,
            "Analizzata": analizzata,
        })

        for metodo in ORDINE_METODI:
            d = carica_pkl_metodo(root_pkl, metodo, idx)
            if d is None:
                continue

            mask_nat, score_map = estrai_output_visuale(metodo, d)
            maschere_native[metodo][idx] = mask_nat
            met_nat = metriche_spaziali(mask_nat, gt_mask)
            righe_visive.append({"Sample_Index": idx, "Metodo": metodo, **met_nat})

            if metodo in METODI_CONTINUI and score_map is not None:
                m_q, q_eff, ties_bad = maschera_top_q(score_map, q=q_top)
                maschere_topq[metodo][idx] = m_q
                if ties_bad:
                    ties_topq.add((metodo, idx))
                met_q = metriche_spaziali(m_q, gt_mask)
                righe_topq.append({
                    "Sample_Index": idx, "Metodo": metodo, "q_nominale": q_top,
                    "q_effettiva": q_eff, "ties_eccessivi": ties_bad, **met_q,
                })

            for stream, tok, sc in estrai_attribuzioni_testo(metodo, d):
                righe_testo.append({"Sample_Index": idx, "Stream": stream, "Parola": tok, "Score": sc})

            # Grandezze multimodali e output specifici
            if metodo == "LIME":
                mr = d["multimodal_results"]
                p_f = float(mr["p_full"])
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "LIME",
                    "vis_reliance": p_f - float(mr["p_no_v"]),
                    "txt_reliance": p_f - float(mr["p_no_t"]),
                    "synergy": p_f - float(mr["p_no_v"]) - float(mr["p_no_t"]) + float(mr["p_none"]),
                    "p_full": p_f,
                })
            elif metodo == "SHAP":
                mr = d["multimodal_results"]
                p_f = float(mr["p_full"])
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "SHAP",
                    "vis_reliance": p_f - float(mr["p_no_v"]),
                    "txt_reliance": p_f - float(mr["p_no_t"]),
                    "p_full": p_f,
                })
            elif metodo == "MM-SHAP":
                mi = d["modality_importance"]
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "MM-SHAP",
                    "perc_img": float(mi["perc"]["image_rx"]),
                    "perc_txt": float(mi["perc"]["text_query"]),
                    "sum_img": float(mi["sum"]["image_rx"]),
                    "sum_txt": float(mi["sum"]["text_query"]),
                })
            elif metodo == "MultiSHAP":
                ic = np.asarray(d["iccs_matrix"], dtype=float)
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "MultiSHAP",
                    "iccs_mean": float(ic.mean()),
                    "iccs_abs_mean": float(np.abs(ic).mean()),
                })
            elif metodo == "MMCE":
                cd = d["counterfactual_data"]
                p_vis = np.asarray(cd["cf_probs_vis"], dtype=float)
                p_txt = np.asarray(cd["cf_probs_txt"], dtype=float)
                n_seg_tot = len(np.unique(cd["segments"]))
                n_words_tot = max(len(gi["question"].split()), 1)
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "MMCE",
                    "flip_vis": int(np.argmax(p_vis)) != pred_idx,
                    "flip_vis_to_target": int(np.argmax(p_vis)) == int(cd["target_idx"]),
                    "flip_txt": int(np.argmax(p_txt)) != pred_idx,
                    "flip_txt_to_target": int(np.argmax(p_txt)) == int(cd["target_idx"]),
                    "frac_sp_removed": len(cd["cf_ids"]) / max(n_seg_tot, 1),
                    "frac_pixels_modified": float(mask_nat.mean()),
                    "n_words_removed": len(cd["removed_words"]),
                    "frac_words_removed": len(cd["removed_words"]) / n_words_tot,
                })
            elif metodo == "DIME":
                righe_multi.append({
                    "Sample_Index": idx, "Metodo": "DIME",
                    "mean_i_uc": float(np.mean(d["i_uc"])),
                    "mean_i_mi": float(np.mean(d["i_mi"])),
                    "mean_t_uc": float(np.mean(d["t_uc"])),
                    "mean_t_mi": float(np.mean(d["t_mi"])),
                })
            elif metodo == "RISE":
                righe_spec.append({
                    "Sample_Index": idx, "Metodo": "RISE",
                    "auc_del": float(d["auc_del"]),
                    "auc_ins": float(d["auc_ins"]),
                    "flip": int(d["new_pred_idx"]) != pred_idx,
                })
            elif metodo == "Anchors":
                ai, at = d["anchor_image_data"], d["anchor_text_data"]
                righe_spec.append({
                    "Sample_Index": idx, "Metodo": "Anchors",
                    "img_n_segments": len(ai["anchor_segment_ids"]),
                    "img_precision": float(ai["precision"]),
                    "img_coverage": float(ai["coverage"]),
                    "txt_n_words": len(at["anchor_words"]),
                    "txt_precision": float(at["precision"]),
                    "txt_coverage": float(at["coverage"]),
                })

    # Tempi di esecuzione dai CSV dei singoli metodi (se presenti)
    tempi_dfs = []
    for metodo in ORDINE_METODI:
        cartella = trova_cartella_metodo(root_pkl, metodo)
        nomi_csv = [REGISTRO_METODI[metodo][2]] + CSV_TEMPI_ALTERNATIVI.get(metodo, [])
        for nome in nomi_csv:
            p_csv = cartella / nome
            if p_csv.exists():
                df_t = pd.read_csv(p_csv)
                if "sample_index" in df_t.columns and "elapsed_seconds" in df_t.columns:
                    df_t = df_t[["sample_index", "elapsed_seconds"]].rename(columns={"sample_index": "Sample_Index"})
                    df_t["Metodo"] = metodo
                    tempi_dfs.append(df_t)
                break
    df_tempi = pd.concat(tempi_dfs, ignore_index=True) if tempi_dfs else pd.DataFrame(columns=["Sample_Index", "elapsed_seconds", "Metodo"])

    return {
        "istanze": pd.DataFrame(righe_istanze),
        "visive": pd.DataFrame(righe_visive),
        "topq": pd.DataFrame(righe_topq),
        "testo": pd.DataFrame(righe_testo),
        "multimodale": pd.DataFrame(righe_multi),
        "specifici": pd.DataFrame(righe_spec),
        "tempi": df_tempi,
        "maschere_native": maschere_native,
        "maschere_topq": maschere_topq,
        "ties_topq": ties_topq,
    }
