"""MMCE (Minimal Multimodal Counterfactual Explanations) per immagine e testo."""

import numpy as np
from PIL import Image
from skimage.segmentation import slic


def esegui_mmce(
    modello,
    global_inputs: dict,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 0.0,
) -> dict:
    """Ricerca il set minimale di superpixel e parole la cui rimozione inverte la predizione
    verso la seconda classe più probabile (con gestione sicura dei pareggi esatti)."""
    img_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]
    probs_orig = np.asarray(global_inputs["probs0"], dtype=np.float32)

    orig_idx = int(np.argmax(probs_orig))
    ordine = np.argsort(probs_orig)[::-1]
    target_idx = int(ordine[1]) if int(ordine[0]) == orig_idx else int(ordine[0])

    # Segmentazione SLIC (0-based)
    segments = slic(img_np, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)
    unique_segments = np.unique(segments)

    # --- 1. Controfattuale visuale ---
    impacts_vis = []
    for seg_id in unique_segments:
        temp_img = img_np.copy()
        temp_img[segments == seg_id] = 0
        new_probs = modello.option_probabilities(Image.fromarray(temp_img), question, options)
        diff = float(new_probs[target_idx] - probs_orig[target_idx])
        impacts_vis.append((int(seg_id), diff))
    impacts_vis.sort(key=lambda x: x[1], reverse=True)

    cf_img = img_np.copy()
    cf_ids = []
    cf_probs_vis = probs_orig.copy()
    visual_history = []

    for seg_id, diff in impacts_vis:
        if diff <= 0:
            break
        cf_ids.append(int(seg_id))
        cf_img[segments == seg_id] = 0
        cf_probs_vis = modello.option_probabilities(Image.fromarray(cf_img), question, options)
        cur_top = int(np.argmax(cf_probs_vis))
        visual_history.append({
            "num_sps": len(cf_ids),
            "removed_ids": list(cf_ids),
            "target_prob": float(cf_probs_vis[target_idx]),
            "delta": float(cf_probs_vis[target_idx] - probs_orig[target_idx]),
            "top_class": options[cur_top],
        })
        if cur_top == target_idx:
            break

    # --- 2. Controfattuale testuale ---
    words = question.split()
    pil_orig = Image.fromarray(img_np)
    impacts_txt = []
    for idx_w, w in enumerate(words):
        q_masked = " ".join("[MASK]" if j == idx_w else tok for j, tok in enumerate(words))
        new_probs = modello.option_probabilities(pil_orig, q_masked, options)
        diff = float(new_probs[target_idx] - probs_orig[target_idx])
        impacts_txt.append((idx_w, w, diff))

    text_impacts = [(w, diff) for _, w, diff in impacts_txt]
    impacts_txt_sorted = sorted(impacts_txt, key=lambda x: x[2], reverse=True)

    removed_indices = set()
    removed_words = []
    cf_probs_txt = probs_orig.copy()
    textual_history = []

    for idx_w, w, diff in impacts_txt_sorted:
        if diff <= 0:
            break
        removed_indices.add(idx_w)
        removed_words.append(w)
        q_masked = " ".join("[MASK]" if j in removed_indices else tok for j, tok in enumerate(words))
        cf_probs_txt = modello.option_probabilities(pil_orig, q_masked, options)
        cur_top = int(np.argmax(cf_probs_txt))
        textual_history.append({
            "masked_words": list(removed_words),
            "target_prob": float(cf_probs_txt[target_idx]),
            "top_class": options[cur_top],
        })
        if cur_top == target_idx:
            break

    return {
        "counterfactual_data": {
            "cf_image": cf_img,
            "cf_ids": cf_ids,
            "cf_probs_vis": cf_probs_vis,
            "cf_probs_txt": cf_probs_txt,
            "target_idx": target_idx,
            "removed_words": removed_words,
            "text_impacts": text_impacts,
            "segments": segments,
            "visual_history": visual_history,
            "textual_history": textual_history,
        },
        "global_inputs": global_inputs,
    }
