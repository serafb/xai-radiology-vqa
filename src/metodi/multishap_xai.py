"""MultiSHAP: stima Monte Carlo delle interazioni cross-modali I_CCS (patch x parola)."""

import numpy as np
from PIL import Image


def esegui_multishap(
    modello,
    global_inputs: dict,
    num_grid_blocks: int = 7,
    n_samples: int = 20,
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

    words = question.split()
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

        q_masked = " ".join(w_tok for w_tok, bit in zip(words, mask_txt) if bit == 1)
        p = float(modello.probabilita_opzioni(Image.fromarray(arr), q_masked, options)[pred_idx])
        cache[chiave] = p
        return p

    iccs_matrix = np.zeros((n_patches, n_words), dtype=np.float64)

    for p_i in range(n_patches):
        for w_j in range(n_words):
            somma = 0.0
            for _ in range(n_samples):
                m_img = rng.integers(0, 2, size=n_patches).tolist()
                m_txt = rng.integers(0, 2, size=n_words).tolist()

                m_img_0, m_img_1 = list(m_img), list(m_img)
                m_txt_0, m_txt_1 = list(m_txt), list(m_txt)
                m_img_0[p_i] = 0
                m_img_1[p_i] = 1
                m_txt_0[w_j] = 0
                m_txt_1[w_j] = 1

                f11 = valuta_maschera(tuple(m_img_1), tuple(m_txt_1))
                f10 = valuta_maschera(tuple(m_img_1), tuple(m_txt_0))
                f01 = valuta_maschera(tuple(m_img_0), tuple(m_txt_1))
                f00 = valuta_maschera(tuple(m_img_0), tuple(m_txt_0))
                somma += (f11 - f10 - f01 + f00)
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
