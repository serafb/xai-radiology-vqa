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
    threshold: float = 0.90,
    seed: int = 1926,
) -> dict:
    """Esegue AnchorImage (SLIC 0-based) e AnchorText separatamente su una singola istanza."""
    image_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]

    def seg_fn(img):
        return slic(img, n_segments=n_segments, compactness=compactness, sigma=sigma, start_label=0)

    def predict_images(batch_np: np.ndarray) -> np.ndarray:
        out = []
        for arr in batch_np:
            pil = Image.fromarray(arr.astype(np.uint8))
            out.append(modello.probabilita_opzioni(pil, question, options))
        return np.asarray(out, dtype=np.float32)

    explainer_img = AnchorImage(
        predict_images,
        image_shape=image_np.shape,
        segmentation_fn=seg_fn,
        images_background=None,
        seed=seed,
    )
    exp_img = explainer_img.explain(image_np, threshold=threshold, p_sample=0.5, tau=0.25)

    segments = exp_img.raw["segments"]
    anchor_seg_ids = [int(i) for i in exp_img.raw.get("feature", [])]

    # AnchorText
    nlp = spacy.load("en_core_web_md")

    def predict_texts(texts: list[str]) -> np.ndarray:
        pil_orig = Image.fromarray(image_np)
        return np.asarray(
            [modello.probabilita_opzioni(pil_orig, t, options) for t in texts],
            dtype=np.float32,
        )

    explainer_txt = AnchorText(
        predictor=predict_texts,
        sampling_strategy="unknown",
        nlp=nlp,
        seed=seed,
    )
    exp_txt = explainer_txt.explain(question, threshold=threshold)

    return {
        "anchor_image_data": {
            "segments": segments,
            "labels": np.unique(segments),
            "anchor_segment_ids": anchor_seg_ids,
            "precision": float(exp_img.precision),
            "coverage": float(exp_img.coverage),
        },
        "anchor_text_data": {
            "anchor_words": list(exp_txt.anchor),
            "precision": float(exp_txt.precision),
            "coverage": float(exp_txt.coverage),
            "raw_instance": question,
        },
        "global_inputs": global_inputs,
    }
