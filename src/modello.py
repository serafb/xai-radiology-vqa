"""Wrapper per MedGemma-4b-it e calcolo delle probabilità sulle opzioni multiple-choice."""

import os
from typing import Sequence

import huggingface_hub
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID_DEFAULT = "google/medgemma-4b-it"


class MedGemmaVQA:
    """Interfaccia unificata per l'inferenza probabilistica di MedGemma-4b-it."""

    def __init__(
        self,
        model_id: str = MODEL_ID_DEFAULT,
        cache_dir: str | None = None,
        hf_token: str | None = None,
        torch_dtype: torch.dtype | str = torch.bfloat16,
    ):
        self.model_id = model_id
        self.cache_dir = cache_dir or os.environ.get("HF_HOME", "./hf_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.environ["HF_HOME"] = self.cache_dir

        token = hf_token or os.environ.get("HF_TOKEN")
        if token:
            huggingface_hub.login(token=token)

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            cache_dir=self.cache_dir,
            do_rescale=False,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            cache_dir=self.cache_dir,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.model.eval()

    @property
    def device(self):
        return self.model.device

    @torch.inference_mode()
    def probabilita_opzioni(
        self,
        immagine_pil: Image.Image,
        domanda: str,
        opzioni: Sequence[str],
    ) -> np.ndarray:
        """Calcola la distribuzione di probabilità normalizzata (softmax sulle log-likelihood)
        sulle opzioni di risposta per la coppia (immagine, domanda)."""
        opzioni_str = "\n- ".join(opzioni)
        user_prompt = (
            "You are given a X-ray image.\n"
            "Answer the following multiple-choice question based ONLY on the image.\n\n"
            f"Question:\n{domanda}\n\n"
            f"Options:\n- {opzioni_str}\n\n"
            "IMPORTANT:\n"
            "- Respond with EXACTLY one of the option texts above.\n"
            "- Do NOT add any explanation or additional text.\n\n"
            "Answer:"
        )

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a medical imaging expert specialized in radiology"}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image", "image": immagine_pil},
                ],
            },
        ]

        base = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
        ).to(self.device)

        base_ids = base["input_ids"]
        base_attn = base["attention_mask"]
        pixel_values = base.get("pixel_values")
        tok = self.processor.tokenizer
        base_len = base_ids.shape[1]

        scores = []
        for opt in opzioni:
            opt_ids = tok(" " + opt, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
            full_ids = torch.cat([base_ids, opt_ids], dim=1)
            full_attn = torch.cat([base_attn, torch.ones_like(opt_ids, device=self.device)], dim=1)

            out = self.model(
                input_ids=full_ids,
                attention_mask=full_attn,
                pixel_values=pixel_values,
                use_cache=False,
            )
            logp = F.log_softmax(out.logits, dim=-1)

            ll = 0.0
            for k in range(opt_ids.shape[1]):
                pos = base_len + k - 1
                ll += logp[0, pos, opt_ids[0, k]].item()
            scores.append(ll)

        scores_arr = np.asarray(scores, dtype=np.float64)
        scores_arr -= scores_arr.max()
        probs = np.exp(scores_arr)
        probs /= probs.sum()
        return probs.astype(np.float32)

    def costruisci_global_inputs(
        self,
        sample_index: int,
        immagine_pil: Image.Image,
        domanda: str,
        opzioni: list[str],
        gt: str,
        box_pixel: list[list[float]],
        probs0: np.ndarray | None = None,
    ) -> dict:
        """Crea il dizionario standard `global_inputs` condiviso da tutti gli 8 metodi."""
        if probs0 is None:
            probs0 = self.probabilita_opzioni(immagine_pil, domanda, opzioni)
        return {
            "image_np": np.array(immagine_pil),
            "question": domanda,
            "options": list(opzioni),
            "pred_idx": int(np.argmax(probs0)),
            "sample_visual_locations": box_pixel,
            "gt": gt,
            "gt_idx": opzioni.index(gt),
            "probs0": np.asarray(probs0, dtype=np.float32),
            "sample_index": int(sample_index),
        }
