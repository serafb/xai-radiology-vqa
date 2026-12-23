"""KernelSHAP per componente visuale (SLIC 0-based), testuale e ablazione multimodale."""

import numpy as np
import shap
from PIL import Image
from skimage.segmentation import slic


def esegui_shap(
    modello,
    global_inputs: dict,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 0.0,
    num_samples_visual: int = 1000,
    num_samples_text: int = 50,
    top_n: int = 5,
) -> dict:
    """Calcola i valori di Shapley visivi e testuali per la classe predetta e l'ablazione top-feature."""
    image_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])
    probs0 = global_inputs["probs0"]

    segments = slic(image_np, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)
    num_segs = int(np.max(segments)) + 1

    # --- 1. KernelSHAP visuale ---
    def predict_visual(masks: np.ndarray) -> np.ndarray:
        risultati = []
        for mask in masks:
            temp_img = image_np.copy()
            for i, active in enumerate(mask):
                if active < 0.5:
                    temp_img[segments == i] = 0
            p = modello.option_probabilities(Image.fromarray(temp_img), question, options)[pred_idx]
            risultati.append(float(p))
        return np.asarray(risultati, dtype=np.float64)

    explainer_v = shap.KernelExplainer(predict_visual, np.zeros((1, num_segs)))
    shap_values_visual = np.asarray(
        explainer_v.shap_values(np.ones((1, num_segs)), nsamples=num_samples_visual),
        dtype=np.float64,
    ).reshape(1, -1)

    # --- 2. KernelSHAP testuale ---
    words = question.split()
    pil_orig = Image.fromarray(image_np)

    def predict_text(masks: np.ndarray) -> np.ndarray:
        risultati = []
        for mask in masks:
            q_pert = " ".join(w for w, active in zip(words, mask) if active >= 0.5)
            p = modello.option_probabilities(pil_orig, q_pert if q_pert else "image", options)[pred_idx]
            risultati.append(float(p))
        return np.asarray(risultati, dtype=np.float64)

    explainer_t = shap.KernelExplainer(predict_text, np.zeros((1, len(words))))
    shap_values_text = np.asarray(
        explainer_t.shap_values(np.ones((1, len(words))), nsamples=num_samples_text),
        dtype=np.float64,
    ).reshape(1, -1)

    # --- 3. Ablazione multimodale (rimozione top-N superpixel e top parola) ---
    v_vals = shap_values_visual.flatten()
    t_vals = shap_values_text.flatten()
    top_seg_ids = [int(i) for i in np.argsort(v_vals)[-top_n:][::-1]]
    top_word_idx = int(np.argmax(t_vals))
    top_word = words[top_word_idx]

    img_no_v = image_np.copy()
    for s_id in top_seg_ids:
        img_no_v[segments == s_id] = 0
    q_no_t = question.replace(top_word, "[MASK]")

    p_full = float(probs0[pred_idx])
    p_no_v = float(modello.option_probabilities(Image.fromarray(img_no_v), question, options)[pred_idx])
    p_no_t = float(modello.option_probabilities(pil_orig, q_no_t, options)[pred_idx])

    return {
        "segments": segments,
        "shap_values_visual": shap_values_visual,
        "shap_values_text": shap_values_text,
        "text_words": words,
        "multimodal_results": {
            "top_seg_ids": top_seg_ids,
            "top_word": top_word,
            "p_full": p_full,
            "p_no_v": p_no_v,
            "p_no_t": p_no_t,
        },
        "config": {
            "n_segments": n_segments,
            "compactness": compactness,
            "sigma": sigma,
            "num_samples_visual": num_samples_visual,
            "num_samples_text": num_samples_text,
            "top_n": top_n,
        },
        "global_inputs": global_inputs,
    }
