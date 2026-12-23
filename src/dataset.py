"""RadiologyMC dataset handling (JSON annotations, images, and Ground Truth masks)."""

from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

DEFAULT_DATASET_URL = (
    "https://raw.githubusercontent.com/serafb/RadiologyMC-dataset/"
    "refs/heads/main/labelled/annotation_radiology_1rx/annotation_radiologymc_1rx.json"
)


def load_annotations(source: str = DEFAULT_DATASET_URL) -> list[dict[str, Any]]:
    """Load RadiologyMC annotations from a local JSON file or remote URL."""
    path = Path(source)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    response = requests.get(source, timeout=60)
    response.raise_for_status()
    return response.json()


def load_instance(
    dataset: list[dict[str, Any]],
    index: int,
    image_cache: dict[int, tuple] | None = None,
) -> tuple[Image.Image, str, list[str], str, list[list[float]]]:
    """Return (image_pil, question, options, correct_answer, pixel_bounding_boxes).

    Bounding-box coordinates are converted from percentages [0, 100]
    to pixel coordinates [x_min, y_min, x_max, y_max].
    """
    if image_cache is not None and index in image_cache:
        return image_cache[index]

    sample = dataset[index]
    response = requests.get(sample["image_target"], timeout=60)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")

    question = sample["question"]
    options = [opt.strip() for opt in sample["options"].split(" | ")]
    gt = sample["correct_answer"]

    w_img, h_img = image.size
    boxes_px = []
    for box in sample.get("label", []):
        x0 = (box["x"] * w_img) / 100.0
        y0 = (box["y"] * h_img) / 100.0
        w = (box["width"] * w_img) / 100.0
        h = (box["height"] * h_img) / 100.0
        boxes_px.append([x0, y0, x0 + w, y0 + h])

    result = (image, question, options, gt, boxes_px)
    if image_cache is not None:
        image_cache[index] = result
    return result


def gt_mask_from_boxes(shape_hw: tuple[int, int], boxes_px: list[list[float]]) -> np.ndarray:
    """Build the binary mask (exact pixel union) of the Ground Truth bounding boxes."""
    mask = np.zeros(shape_hw, dtype=bool)
    for x0, y0, x1, y1 in boxes_px:
        mask[int(y0):int(y1), int(x0):int(x1)] = True
    return mask


def gt_area_fraction(shape_hw: tuple[int, int], boxes_px: list[list[float]]) -> float:
    """Return the fraction of total image area covered by the GT bounding-box union."""
    return float(gt_mask_from_boxes(shape_hw, boxes_px).mean())
