"""LIME multimodale (visivo SLIC, testuale e ablazione delle principali evidenze)."""

import numpy as np
from lime import lime_image, lime_text
from PIL import Image
from skimage.segmentation import slic


def esegui_lime(
    modello,
    global_inputs: dict,
    num_samples_vis: int = 1000,
    num_samples_txt: int = 5000,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 0.0,
    num_features_vis: int = 3,
    num_features_txt: int = 10,
    seed: int = 42,
) -> dict:
    """Esegue LIME visivo, LIME testuale e l'ablazione multimodale su una singola istanza."""
    image_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])
    probs0 = global_inputs["probs0"]

    def seg_fn(img):
        return slic(img, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)

    def predict_images(batch_np: np.ndarray) -> np.ndarray:
        out = []
        for arr in batch_np:
            pil = Image.fromarray(arr.astype(np.uint8))
            out.append(modello.option_probabilities(pil, question, options))
        return np.asarray(out, dtype=np.float32)

    explainer_img = lime_image.LimeImageExplainer(random_state=seed)
    exp_img = explainer_img.explain_instance(
        image_np,
        classifier_fn=predict_images,
        top_labels=len(options),
        hide_color=0,
        num_samples=num_samples_vis,
        segmentation_fn=seg_fn,
    )

    segments = exp_img.segments
    local_exp = exp_img.local_exp[pred_idx]
    heatmap = np.zeros(segments.shape, dtype=np.float64)
    for seg_id, peso in local_exp:
        heatmap[segments == seg_id] = peso

    temp_pos, mask_pos = exp_img.get_image_and_mask(
        pred_idx, positive_only=True, num_features=num_features_vis, hide_rest=False
    )
    temp_all, mask_all = exp_img.get_image_and_mask(
        pred_idx, positive_only=False, num_features=num_features_vis, hide_rest=False
    )

    # LIME testuale
    def predict_texts(texts: list[str]) -> np.ndarray:
        pil_orig = Image.fromarray(image_np)
        return np.asarray(
            [modello.option_probabilities(pil_orig, t, options) for t in texts],
            dtype=np.float32,
        )

    explainer_txt = lime_text.LimeTextExplainer(class_names=options, random_state=seed)
    exp_txt = explainer_txt.explain_instance(
        question,
        classifier_fn=predict_texts,
        labels=(pred_idx,),
        num_features=num_features_txt,
        num_samples=num_samples_txt,
    )
    text_as_list = exp_txt.as_list(label=pred_idx)

    # Ablazione multimodale (rimozione top superpixel positivi e top parola)
    top_seg_ids = [int(seg_id) for seg_id, w in sorted(local_exp, key=lambda x: x[1], reverse=True)[:num_features_vis]]
    top_word = max(text_as_list, key=lambda x: abs(x[1]))[0] if text_as_list else ""

    img_masked = image_np.copy()
    for s_id in top_seg_ids:
        img_masked[segments == s_id] = 0
    q_masked = question.replace(top_word, "[MASK]") if top_word else question

    p_full = float(probs0[pred_idx])
    p_no_v = float(modello.option_probabilities(Image.fromarray(img_masked), question, options)[pred_idx])
    p_no_t = float(modello.option_probabilities(Image.fromarray(image_np), q_masked, options)[pred_idx])
    p_none = float(modello.option_probabilities(Image.fromarray(img_masked), q_masked, options)[pred_idx])

    return {
        "image_config": {
            "num_samples": num_samples_vis,
            "n_segments": n_segments,
            "compactness": compactness,
            "sigma": sigma,
            "hide_color": 0,
        },
        "image_segments": segments,
        "image_labels": np.unique(segments),
        "image_temp_all": temp_all,
        "image_mask_all": mask_all,
        "image_temp_pos": temp_pos,
        "image_mask_pos": mask_pos,
        "image_heatmap": heatmap,
        "text_explanation_data": {"as_list": text_as_list},
        "multimodal_results": {
            "target_label": options[pred_idx],
            "segments": segments,
            "top_seg_ids": top_seg_ids,
            "top_word": top_word,
            "question": question,
            "q_masked": q_masked,
            "p_full": p_full,
            "p_no_v": p_no_v,
            "p_no_t": p_no_t,
            "p_none": p_none,
            "vis_reliance": (p_full - p_no_v) / p_full if p_full > 0 else 0.0,
            "txt_reliance": (p_full - p_no_t) / p_full if p_full > 0 else 0.0,
            "synergy_score": p_full - p_no_v - p_no_t + p_none,
        },
        "global_inputs": global_inputs,
    }
