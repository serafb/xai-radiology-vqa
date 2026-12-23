"""RISE: mappa continua di salienza visuale, curve Deletion/Insertion e ablazione top-k%."""

import numpy as np
from PIL import Image


def genera_maschere_rise(
    input_size: tuple[int, int],
    n_masks: int = 5000,
    grid_size: int = 8,
    p1: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Genera maschere casuali upsamplate bilinearmente secondo Petsiuk et al. (2018)."""
    rng = rng or np.random.default_rng(42)
    cell_size = np.ceil(np.array(input_size) / grid_size).astype(int)
    up_size = (grid_size + 1) * cell_size
    masks = np.empty((n_masks, *input_size), dtype=np.float32)

    for i in range(n_masks):
        grid = (rng.random((grid_size, grid_size)) < p1).astype(np.float32)
        up = np.array(Image.fromarray(grid).resize((int(up_size[1]), int(up_size[0])), resample=Image.BILINEAR))
        x = int(rng.integers(0, cell_size[1]))
        y = int(rng.integers(0, cell_size[0]))
        masks[i] = up[y:y + input_size[0], x:x + input_size[1]]
    return masks


def esegui_rise(
    modello,
    global_inputs: dict,
    n_masks: int = 5000,
    grid_size: int = 8,
    p1: float = 0.5,
    steps: int = 30,
    top_k: int = 10,
    seed: int = 42,
) -> dict:
    """Calcola la mappa di salienza RISE, le curve Deletion/Insertion e il test di ablazione top-k%."""
    rng = np.random.default_rng(seed)
    image_np = global_inputs["image_np"]
    question = global_inputs["question"]
    options = global_inputs["options"]
    pred_idx = int(global_inputs["pred_idx"])

    h, w = image_np.shape[:2]
    masks = genera_maschere_rise((h, w), n_masks=n_masks, grid_size=grid_size, p1=p1, rng=rng)

    salience = np.zeros((h, w), dtype=np.float32)
    for mask in masks:
        masked_img = (image_np * mask[..., np.newaxis]).astype(np.uint8)
        probs = modello.option_probabilities(Image.fromarray(masked_img), question, options)
        salience += probs[pred_idx] * mask
    salience /= (n_masks * p1)

    # Curve Deletion e Insertion
    total_pixels = h * w
    sorted_indices = np.argsort(salience.flatten())[::-1]
    img_del = image_np.copy().reshape(-1, 3)
    img_ins = np.zeros_like(img_del)

    p_orig = float(modello.option_probabilities(Image.fromarray(image_np), question, options)[pred_idx])
    p_black = float(modello.option_probabilities(Image.fromarray(np.zeros_like(image_np)), question, options)[pred_idx])
    del_probs = [p_orig]
    ins_probs = [p_black]

    step_size = total_pixels // steps
    flat_orig = image_np.reshape(-1, 3)
    for s in range(steps):
        idx_slice = sorted_indices[s * step_size:(s + 1) * step_size]
        img_del[idx_slice] = 0
        img_ins[idx_slice] = flat_orig[idx_slice]
        del_probs.append(float(modello.option_probabilities(Image.fromarray(img_del.reshape(h, w, 3)), question, options)[pred_idx]))
        ins_probs.append(float(modello.option_probabilities(Image.fromarray(img_ins.reshape(h, w, 3)), question, options)[pred_idx]))

    auc_del = float(np.trapezoid(del_probs, dx=1.0 / steps))
    auc_ins = float(np.trapezoid(ins_probs, dx=1.0 / steps))

    # Test di ablazione top-k% pixel
    soglia = np.percentile(salience, 100.0 - top_k)
    impact_mask = salience >= soglia
    cf_image = image_np.copy()
    cf_image[impact_mask] = 0
    cf_probs = modello.option_probabilities(Image.fromarray(cf_image), question, options)
    new_pred_idx = int(np.argmax(cf_probs))

    return {
        "rise_heatmap": salience,
        "del_probabilities": del_probs,
        "ins_probabilities": ins_probs,
        "auc_del": auc_del,
        "auc_ins": auc_ins,
        "cf_image": cf_image,
        "cf_probs": cf_probs,
        "new_pred_idx": new_pred_idx,
        "impact_mask": impact_mask,
        "config": {
            "n_masks": n_masks,
            "grid_size": grid_size,
            "p1": p1,
            "steps": steps,
            "top_k": top_k,
        },
        "global_inputs": global_inputs,
    }
