"""MultiSHAP: stima Monte Carlo delle interazioni cross-modali I_CCS (patch x parola)."""

import re
import numpy as np
from PIL import Image


def esegui_multishap(
    modello,
    global_inputs: dict,
    num_grid_blocks: int = 7,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict:
    """Calcola la matrice di interazione cross-modale I_CCS tra una griglia regolare
    (num_grid_blocks x num_grid_blocks) e le parole della domanda per la classe predetta."""
    rng = np.random.default_rng(seed)
    image_np = global_inputs["image_np"]
    pil_orig = Image.fromarray(image_np)
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])

    words = re.findall(r"\b\w+\b", question) or question.split()
    n_patches = num_grid_blocks * num_grid_blocks
    n_words = len(words)

    w, h = pil_orig.size
    patch_w = w // num_grid_blocks
    patch_h = h // num_grid_blocks
    img_cropped = np.array(pil_orig.resize((patch_w * num_grid_blocks, patch_h * num_grid_blocks)))

    cache: dict[tuple, float] = {}

    def valuta_maschera(mask_img: tuple[int, ...], mask_txt: tuple[int, ...]) -> float:
        chiave = (mask_img, mask_txt)
        if chiave in cache:
            return cache[chiave]

        arr = img_cropped.copy()
        idx_p = 0
        for r in range(num_grid_blocks):
            for c in range(num_grid_blocks):
                if mask_img[idx_p] == 0:
                    arr[r * patch_h:(r + 1) * patch_h, c * patch_w:(c + 1) * patch_w] = 0
                idx_p += 1

        q_masked = " ".join(w_tok if bit == 1 else "[MASK]" for w_tok, bit in zip(words, mask_txt))
        probs = modello.option_probabilities(Image.fromarray(arr), q_masked, options)
        score = float(np.log(float(probs[pred_idx]) + 1e-12))
        cache[chiave] = score
        return score

    iccs_matrix = np.zeros((n_patches, n_words), dtype=np.float64)

    for p_i in range(n_patches):
        other_patches = [p for p in range(n_patches) if p != p_i]
        for w_j in range(n_words):
            other_words = [w_idx for w_idx in range(n_words) if w_idx != w_j]
            somma = 0.0
            for _ in range(n_samples):
                sub_p_size = int(rng.integers(0, len(other_patches) + 1))
                sub_w_size = int(rng.integers(0, len(other_words) + 1))

                sub_p = rng.choice(other_patches, sub_p_size, replace=False) if sub_p_size > 0 else []
                sub_w = rng.choice(other_words, sub_w_size, replace=False) if sub_w_size > 0 else []

                m_img_0 = [0] * n_patches
                for p in sub_p:
                    m_img_0[int(p)] = 1
                m_txt_0 = [0] * n_words
                for w_idx in sub_w:
                    m_txt_0[int(w_idx)] = 1

                m_img_1 = list(m_img_0)
                m_img_1[p_i] = 1
                m_txt_1 = list(m_txt_0)
                m_txt_1[w_j] = 1

                v00 = valuta_maschera(tuple(m_img_0), tuple(m_txt_0))
                v10 = valuta_maschera(tuple(m_img_1), tuple(m_txt_0))
                v01 = valuta_maschera(tuple(m_img_0), tuple(m_txt_1))
                v11 = valuta_maschera(tuple(m_img_1), tuple(m_txt_1))
                somma += (v11 - v10) - (v01 - v00)
            iccs_matrix[p_i, w_j] = somma / n_samples

    return {
        "iccs_matrix": iccs_matrix,
        "words": words,
        "config": {
            "num_grid_blocks": num_grid_blocks,
            "n_samples": n_samples,
        },
        "global_inputs": global_inputs,
    }
