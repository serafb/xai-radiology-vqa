"""Anchors (regole locali sufficienti) per componente visuale e testuale."""

import numpy as np
import spacy
from alibi.explainers import AnchorImage, AnchorText
from PIL import Image
from skimage.segmentation import slic


def esegui_anchors(
    modello,
    global_inputs: dict,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 0.0,
    threshold_vis: float = 0.90,
    threshold_txt: float = 0.95,
    delta: float = 0.10,
    tau: float = 0.15,
    min_samples_start: int = 100,
    batch_size: int = 100,
    beam_size: int = 1,
    p_sample: float = 0.50,
    coverage_samples: int = 10000,
    max_anchor_size: int = 3,
    seed: int = 1926,
) -> dict:
    """Esegue AnchorImage (SLIC 0-based), AnchorText e il test di stabilità alla rimozione delle ancore."""
    image_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])
    probs0 = global_inputs["probs0"]

    def seg_fn(img):
        return slic(img, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)

    def predict_images(batch_np: np.ndarray) -> np.ndarray:
        if batch_np is None or batch_np.shape[0] == 0:
            return np.zeros((0, len(options)), dtype=np.float32)
        out = []
        for arr in batch_np:
            pil = Image.fromarray(arr.astype(np.uint8))
            out.append(modello.option_probabilities(pil, question, options))
        return np.asarray(out, dtype=np.float32)

    explainer_img = AnchorImage(
        predict_images,
        image_shape=image_np.shape,
        segmentation_fn=seg_fn,
        images_background=np.zeros_like(image_np[None]),
        seed=seed,
    )
    exp_img = explainer_img.explain(
        image_np,
        threshold=threshold_vis,
        delta=delta,
        tau=tau,
        min_samples_start=min_samples_start,
        batch_size=batch_size,
        beam_size=beam_size,
        p_sample=p_sample,
        coverage_samples=coverage_samples,
        stop_on_first=False,
        max_anchor_size=max_anchor_size,
    )

    segments = exp_img.raw["segments"]
    anchor_seg_ids = [int(i) for i in exp_img.raw.get("feature", [])]

    # AnchorText
    nlp = spacy.load("en_core_web_md")

    def predict_texts(texts: list[str]) -> np.ndarray:
        pil_orig = Image.fromarray(image_np)
        return np.asarray(
            [int(np.argmax(modello.option_probabilities(pil_orig, t, options))) for t in texts],
            dtype=np.int64,
        )

    explainer_txt = AnchorText(
        predictor=predict_texts,
        sampling_strategy="unknown",
        nlp=nlp,
        seed=seed,
    )
    exp_txt = explainer_txt.explain(
        question,
        threshold=threshold_txt,
        coverage_samples=coverage_samples,
    )
    anchor_words = list(exp_txt.anchor)

    # Estensione multimodale: stabilità alla rimozione delle ancore visuale e testuale
    img_no_v = image_np.copy()
    for s_id in anchor_seg_ids:
        img_no_v[segments == s_id] = 0

    q_no_t = question
    for w in anchor_words:
        q_no_t = q_no_t.replace(w, "UNK")

    probs_no_v = modello.option_probabilities(Image.fromarray(img_no_v), question, options)
    probs_no_t = modello.option_probabilities(Image.fromarray(image_np), q_no_t, options)
    probs_none = modello.option_probabilities(Image.fromarray(img_no_v), q_no_t, options)

    return {
        "anchor_image_data": {
            "segments": segments,
            "labels": np.unique(segments),
            "anchor_segment_ids": anchor_seg_ids,
            "precision": float(exp_img.precision),
            "coverage": float(exp_img.coverage),
        },
        "anchor_text_data": {
            "anchor_words": anchor_words,
            "precision": float(exp_txt.precision),
            "coverage": float(exp_txt.coverage),
            "raw_instance": question,
        },
        "multimodal_results": {
            "p_full": float(probs0[pred_idx]),
            "p_no_v": float(probs_no_v[pred_idx]),
            "p_no_t": float(probs_no_t[pred_idx]),
            "p_none": float(probs_none[pred_idx]),
            "label_full": options[pred_idx],
            "label_no_v": options[int(np.argmax(probs_no_v))],
            "label_no_t": options[int(np.argmax(probs_no_t))],
            "label_none": options[int(np.argmax(probs_none))],
        },
        "global_inputs": global_inputs,
    }
