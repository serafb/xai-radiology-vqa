"""DIME: decomposizione in contributo unimodale (UC) e interazione multimodale (MI)."""

import numpy as np
import torch
from PIL import Image
from skimage.segmentation import slic

from ..dataset import load_instance


def _scomposizione_uc_mi(L_matrix: torch.Tensor, k_idx: int, target_cls: int) -> tuple[float, float]:
    """Applica la decomposizione DIME: UC = E[M|x1] + E[M|x2] - E[M], MI = M - UC."""
    avg_img = torch.mean(L_matrix[k_idx, :], dim=0)
    avg_txt = torch.mean(L_matrix[:, k_idx], dim=0)
    avg_glob = torch.mean(L_matrix, dim=(0, 1))
    uc = float((avg_img + avg_txt - avg_glob)[target_cls].item())
    m_full = float(L_matrix[k_idx, k_idx, target_cls].item())
    return uc, m_full - uc


@torch.inference_mode()
def esegui_dime(
    modello,
    global_inputs: dict,
    dataset: list[dict],
    cache_immagini: dict | None = None,
    n_global: int = 50,
    perturbations: int = 1000,
    n_slic_segments: int = 50,
    seed: int = 42,
) -> dict:
    """Esegue DIME sulla classe predetta dal modello con superpixel SLIC 0-based."""
    rng = np.random.default_rng(seed)
    idx_target = int(global_inputs["sample_index"])
    options = global_inputs["options"]

    altri = [i for i in range(len(dataset)) if i != idx_target]
    dime_indices = [idx_target] + [int(x) for x in rng.choice(altri, size=n_global - 1, replace=False)]
    cached_samples = [load_instance(dataset, i, cache_immagini) for i in dime_indices]

    # Costruzione matrice L iniziale (N x N x C)
    N, C = len(dime_indices), len(options)
    L_init = torch.zeros(N, N, C, device=modello.device, dtype=torch.float32)
    for i in range(N):
        img_i = cached_samples[i][0]
        for j in range(N):
            txt_j = cached_samples[j][1]
            probs = modello.option_probabilities(img_i, txt_j, options)
            L_init[i, j] = torch.tensor(probs, device=modello.device, dtype=torch.float32)

    k = 0
    target_cls = int(L_init[k, k].argmax().item())
    orig_uc, orig_mi = _scomposizione_uc_mi(L_init, k, target_cls)

    # 1. Analisi testuale (leave-one-out sulla colonna k)
    words = cached_samples[k][1].split()
    t_uc, t_mi = [], []
    for i in range(len(words)):
        perturbed_txt = " ".join(words[:i] + words[i + 1:])
        L_prime = L_init.clone()
        for n in range(N):
            probs = modello.option_probabilities(cached_samples[n][0], perturbed_txt, options)
            L_prime[n, k] = torch.tensor(probs, device=modello.device, dtype=torch.float32)
        uc, mi = _scomposizione_uc_mi(L_prime, k, target_cls)
        t_uc.append(orig_uc - uc)
        t_mi.append(orig_mi - mi)

    # 2. Analisi visuale (perturbazioni casuali di superpixel SLIC 0-based sulla riga k)
    img_np = np.array(cached_samples[k][0])
    segs = slic(img_np, n_segments=n_slic_segments, compactness=10, sigma=0, start_label=0)
    num_segs = int(np.max(segs)) + 1
    i_uc = np.zeros(num_segs, dtype=np.float64)
    i_mi = np.zeros(num_segs, dtype=np.float64)

    for _ in range(perturbations):
        mask = rng.binomial(1, 0.5, num_segs)
        temp_img = img_np.copy()
        for sid in range(num_segs):
            if mask[sid] == 0:
                temp_img[segs == sid] = 0
        temp_pil = Image.fromarray(temp_img)
        L_prime = L_init.clone()
        for n in range(N):
            probs = modello.option_probabilities(temp_pil, cached_samples[n][1], options)
            L_prime[k, n] = torch.tensor(probs, device=modello.device, dtype=torch.float32)
        uc, mi = _scomposizione_uc_mi(L_prime, k, target_cls)
        for sid in range(num_segs):
            if mask[sid] == 1:
                i_uc[sid] += uc
                i_mi[sid] += mi

    return {
        "L_init": L_init.detach().cpu().numpy().astype(np.float32),
        "dime_indices": dime_indices,
        "target_cls": target_cls,
        "words": words,
        "t_uc": t_uc,
        "t_mi": t_mi,
        "i_uc": i_uc,
        "i_mi": i_mi,
        "segments": segs,
        "config": {
            "n_global": n_global,
            "perturbations": perturbations,
            "n_slic_segments": n_slic_segments,
        },
        "global_inputs": global_inputs,
    }
