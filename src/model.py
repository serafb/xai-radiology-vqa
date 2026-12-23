"""Wrapper for MedGemma-4b-it and probability computation over multiple-choice options."""

import os
from typing import Sequence

import huggingface_hub
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_MODEL_ID = "google/medgemma-4b-it"


class MedGemmaVQA:
    """Unified interface for probabilistic VQA inference with MedGemma-4b-it."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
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
    def option_probabilities(
        self,
        image_pil: Image.Image,
        question: str,
        options: Sequence[str],
    ) -> np.ndarray:
        """Compute the normalized probability distribution (softmax over log-likelihoods)
        across candidate answer options for the given (image, question) pair."""
        options_str = "\n- ".join(options)
        user_prompt = (
            "You are given a X-ray image.\n"
            "Answer the following multiple-choice question based ONLY on the image.\n\n"
            f"Question:\n{question}\n\n"
            f"Options:\n- {options_str}\n\n"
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
                    {"type": "image", "image": image_pil},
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
        for opt in options:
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

    def build_global_inputs(
        self,
        sample_index: int,
        image_pil: Image.Image,
        question: str,
        options: list[str],
        gt: str,
        boxes_px: list[list[float]],
        probs0: np.ndarray | None = None,
    ) -> dict:
        """Build the standard `global_inputs` dictionary shared across all 8 XAI methods."""
        if probs0 is None:
            probs0 = self.option_probabilities(image_pil, question, options)
        return {
            "image_np": np.array(image_pil),
            "question": question,
            "options": list(options),
            "pred_idx": int(np.argmax(probs0)),
            "sample_visual_locations": boxes_px,
            "gt": gt,
            "gt_idx": options.index(gt),
            "probs0": np.asarray(probs0, dtype=np.float32),
            "sample_index": int(sample_index),
        }
