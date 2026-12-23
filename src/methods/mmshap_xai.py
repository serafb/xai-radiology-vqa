"""MM-SHAP: attribuzioni Shapley multimodali e peso relativo immagine vs testo."""

import numpy as np
import shap
from PIL import Image
from skimage.segmentation import slic


def esegui_mmshap(
    modello,
    global_inputs: dict,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 0.0,
    n_samples: int = 1000,
) -> dict:
    """Calcola i valori di Shapley per immagine e testo su tutte le classi e la quota
    di importanza multimodale (modality_importance) sulla classe predetta."""
    image_np = global_inputs["image_np"]
    pil_orig = Image.fromarray(image_np)
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])

    segments = slic(image_np, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)
    num_segments = int(np.max(segments)) + 1
    words = question.split()
    num_words = len(words)

    def predict_image(masks: np.ndarray) -> np.ndarray:
        risultati = []
        for mask in masks:
            temp_img = image_np.copy()
            for i, active in enumerate(mask):
                if active < 0.5:
                    temp_img[segments == i] = 0
            risultati.append(modello.option_probabilities(Image.fromarray(temp_img), question, options))
        return np.asarray(risultati, dtype=np.float64)

    def predict_text(masks: np.ndarray) -> np.ndarray:
        risultati = []
        for mask in masks:
            q_pert = " ".join(w for w, active in zip(words, mask) if active >= 0.5)
            if not q_pert.strip():
                q_pert = " "
            risultati.append(modello.option_probabilities(pil_orig, q_pert, options))
        return np.asarray(risultati, dtype=np.float64)

    explainer_img = shap.KernelExplainer(predict_image, np.zeros((1, num_segments)))
    sv_img = np.asarray(explainer_img.shap_values(np.ones((1, num_segments)), nsamples=n_samples), dtype=np.float64)
    if sv_img.ndim == 2:
        sv_img = sv_img.reshape(1, num_segments, -1)

    explainer_txt = shap.KernelExplainer(predict_text, np.zeros((1, num_words)))
    sv_txt = np.asarray(explainer_txt.shap_values(np.ones((1, num_words)), nsamples=n_samples), dtype=np.float64)
    if sv_txt.ndim == 2:
        sv_txt = sv_txt.reshape(1, num_words, -1)

    # Estrazione esplicita della classe predetta
    sv_img_pred = sv_img[0, :, pred_idx]
    sv_txt_pred = sv_txt[0, :, pred_idx]

    sum_img = float(np.sum(np.abs(sv_img_pred)))
    sum_txt = float(np.sum(np.abs(sv_txt_pred)))
    tot = sum_img + sum_txt
    perc_img = (100.0 * sum_img / tot) if tot > 0 else 0.0
    perc_txt = (100.0 * sum_txt / tot) if tot > 0 else 0.0

    return {
        "sv_img": sv_img,
        "sv_txt": sv_txt,
        "segments": segments,
        "txt_words": words,
        "modality_importance": {
            "sum": {"image_rx": sum_img, "text_query": sum_txt},
            "perc": {"image_rx": perc_img, "text_query": perc_txt},
        },
        "config": {
            "n_segments": n_segments,
            "compactness": compactness,
            "sigma": sigma,
            "n_samples": n_samples,
        },
        "global_inputs": global_inputs,
    }
