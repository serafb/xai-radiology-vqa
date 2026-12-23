#!/usr/bin/env python3
"""Unified CLI to run one or all 8 XAI methods on MedGemma-4b-it / RadiologyMC.

Examples:
  # Run using a JSON configuration file
  HF_TOKEN=hf_xxx python 01_run_xai.py --config config.json

  # Override a specific method and instance from config.json (e.g., SLURM array job)
  HF_TOKEN=hf_xxx python 01_run_xai.py --config config.json --method DIME --sample-index 3

  # Run directly via CLI flags without a config file
  HF_TOKEN=hf_xxx python 01_run_xai.py --method all --start 0 --end 77 --output-dir ./output_pkl --skip-existing
"""

import argparse
import csv
import datetime
import json
import pickle
import time
from pathlib import Path

import torch

from src.dataset import DEFAULT_DATASET_URL, load_annotations, load_instance
from src.methods import METHOD_ORDER, METHOD_REGISTRY, load_method_function
from src.model import DEFAULT_MODEL_ID, MedGemmaVQA

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "auto": "auto",
}


def load_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def log_execution_time(csv_path: Path, sample_idx: int, start_dt, end_dt, elapsed: float) -> None:
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["sample_index", "start_time", "end_time", "elapsed_seconds"])
        writer.writerow([sample_idx, start_dt.isoformat(sep=" "), end_dt.isoformat(sep=" "), f"{elapsed:.2f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal XAI methods on MedGemma-4b-it.")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON configuration file (e.g., config.json).")
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=METHOD_ORDER + ["all"],
        help="XAI method to run, or 'all' (overrides config.json).",
    )
    parser.add_argument("--sample-index", type=int, default=None, help="Single instance index (0..77).")
    parser.add_argument("--start", type=int, default=None, help="Start index when --sample-index is not set.")
    parser.add_argument("--end", type=int, default=None, help="Inclusive end index.")
    parser.add_argument("--output-dir", type=str, default=None, help="Root directory for saving PKL outputs.")
    parser.add_argument("--dataset-json", type=str, default=None, help="Local path or URL of the dataset JSON.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Hugging Face cache directory.")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (or HF_TOKEN env variable).")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed for reproducibility.")
    parser.add_argument("--skip-existing", action="store_true", default=None, help="Skip already generated PKL files.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    mdl_cfg = cfg.get("model", {})
    exe_cfg = cfg.get("execution", {})
    methods_cfg = cfg.get("methods", {})

    method_choice = args.method or exe_cfg.get("method")
    if not method_choice:
        parser.error("Either --method or --config (with execution.method) must be provided.")

    start_idx = args.start if args.start is not None else int(ds_cfg.get("start", 0))
    end_idx = args.end if args.end is not None else int(ds_cfg.get("end", 77))
    output_dir = args.output_dir or exe_cfg.get("output_dir", "./output_pkl")
    dataset_source = args.dataset_json or ds_cfg.get("source", DEFAULT_DATASET_URL)
    cache_dir = args.cache_dir or mdl_cfg.get("cache_dir")
    model_id = mdl_cfg.get("model_id", DEFAULT_MODEL_ID)
    dtype_key = str(mdl_cfg.get("torch_dtype", "bfloat16")).lower()
    torch_dtype = DTYPE_MAP.get(dtype_key, torch.bfloat16)
    seed = args.seed if args.seed is not None else int(exe_cfg.get("seed", 42))
    skip_existing = args.skip_existing if args.skip_existing is not None else bool(exe_cfg.get("skip_existing", False))

    out_root = Path(output_dir)
    dataset = load_annotations(dataset_source)
    model = MedGemmaVQA(model_id=model_id, cache_dir=cache_dir, hf_token=args.hf_token, torch_dtype=torch_dtype)

    methods = METHOD_ORDER if method_choice == "all" else [method_choice]
    indices = [args.sample_index] if args.sample_index is not None else list(range(start_idx, end_idx + 1))
    image_cache: dict = {}

    for method in methods:
        subfolder, pkl_pattern, csv_name, _ = METHOD_REGISTRY[method]
        method_fn = load_method_function(method)
        method_kwargs = dict(methods_cfg.get(method, {}))
        method_dir = out_root / subfolder
        method_dir.mkdir(parents=True, exist_ok=True)
        timings_csv = method_dir / csv_name

        for idx in indices:
            pkl_path = method_dir / pkl_pattern.format(i=idx)
            if skip_existing and pkl_path.exists():
                print(f"[SKIP] {method} ID={idx} already exists.", flush=True)
                continue

            print(f"[RUN] {method} — instance {idx}", flush=True)
            t0 = time.time()
            dt_start = datetime.datetime.now()

            img, question, options, gt, locs = load_instance(dataset, idx, image_cache)
            global_inputs = model.build_global_inputs(idx, img, question, options, gt, locs)

            if method == "DIME":
                result = method_fn(
                    model, global_inputs, dataset=dataset, cache_immagini=image_cache, seed=seed + idx, **method_kwargs
                )
            elif method in {"LIME", "Anchors", "MultiSHAP", "RISE"}:
                result = method_fn(model, global_inputs, seed=seed + idx, **method_kwargs)
            else:
                result = method_fn(model, global_inputs, **method_kwargs)

            with open(pkl_path, "wb") as f:
                pickle.dump(result, f)

            elapsed = time.time() - t0
            log_execution_time(timings_csv, idx, dt_start, datetime.datetime.now(), elapsed)
            print(f"[OK]  {method} ID={idx} saved in {elapsed:.1f}s -> {pkl_path}", flush=True)


if __name__ == "__main__":
    main()
