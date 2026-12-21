"""Gestione del dataset RadiologyMC (annotazioni JSON, immagini e Ground Truth)."""

from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

URL_DATASET_DEFAULT = (
    "https://raw.githubusercontent.com/serafb/RadiologyMC-dataset/"
    "refs/heads/main/labelled/annotation_radiology_1rx/annotation_radiologymc_1rx.json"
)


def carica_annotazioni(sorgente: str = URL_DATASET_DEFAULT) -> list[dict[str, Any]]:
    """Carica le annotazioni RadiologyMC da file JSON locale o URL."""
    percorso = Path(sorgente)
    if percorso.exists():
        with open(percorso, "r", encoding="utf-8") as f:
            return json.load(f)
    risposta = requests.get(sorgente, timeout=60)
    risposta.raise_for_status()
    return risposta.json()


def carica_istanza(
    dataset: list[dict[str, Any]],
    indice: int,
    cache_immagini: dict[int, tuple] | None = None,
) -> tuple[Image.Image, str, list[str], str, list[list[float]]]:
    """Restituisce (immagine_PIL, domanda, opzioni, risposta_corretta, bounding_box_pixel).

    Le coordinate delle bounding box sono convertite da percentuali [0, 100]
    a coordinate pixel [x_min, y_min, x_max, y_max].
    """
    if cache_immagini is not None and indice in cache_immagini:
        return cache_immagini[indice]

    campione = dataset[indice]
    risposta = requests.get(campione["image_target"], timeout=60)
    risposta.raise_for_status()
    immagine = Image.open(BytesIO(risposta.content)).convert("RGB")

    domanda = campione["question"]
    opzioni = [opt.strip() for opt in campione["options"].split(" | ")]
    gt = campione["correct_answer"]

    w_img, h_img = immagine.size
    box_pixel = []
    for box in campione.get("label", []):
        x0 = (box["x"] * w_img) / 100.0
        y0 = (box["y"] * h_img) / 100.0
        w = (box["width"] * w_img) / 100.0
        h = (box["height"] * h_img) / 100.0
        box_pixel.append([x0, y0, x0 + w, y0 + h])

    risultato = (immagine, domanda, opzioni, gt, box_pixel)
    if cache_immagini is not None:
        cache_immagini[indice] = risultato
    return risultato


def maschera_gt_da_box(forma_hw: tuple[int, int], box_pixel: list[list[float]]) -> np.ndarray:
    """Costruisce la maschera binaria (unione esatta su pixel) delle bounding box GT."""
    maschera = np.zeros(forma_hw, dtype=bool)
    for x0, y0, x1, y1 in box_pixel:
        maschera[int(y0):int(y1), int(x0):int(x1)] = True
    return maschera


def area_gt_frazione(forma_hw: tuple[int, int], box_pixel: list[list[float]]) -> float:
    """Restituisce la frazione di superficie dell'immagine coperta dall'unione delle GT."""
    return float(maschera_gt_da_box(forma_hw, box_pixel).mean())
