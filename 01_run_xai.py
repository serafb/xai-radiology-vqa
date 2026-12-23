#!/usr/bin/env python3
"""Unified CLI to run one or all 8 XAI methods on MedGemma-4b-it / RadiologyMC.

Examples:
  # Single method on a single instance (e.g., SLURM array job)
  HF_TOKEN=hf_xxx python 01_run_xai.py --method DIME --sample-index 3 --output-dir ./output_pkl

  # All 8 methods on the entire dataset (0..77)
  HF_TOKEN=hf_xxx python 01_run_xai.py --method all --start 0 --end 77 --output-dir ./output_pkl --skip-existing
"""

import argparse
import csv
import datetime
import pickle
import time
from pathlib import Path

from src.dataset import URL_DATASET_DEFAULT, carica_annotazioni, carica_istanza
from src.metodi import ORDINE_METODI, REGISTRO_METODI, carica_funzione_metodo
from src.modello import MedGemmaVQA


def log_execution_time(csv_path: Path, sample_idx: int, start_dt, end_dt, elapsed: float) -> None:
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["sample_index", "start_time", "end_time", "elapsed_seconds"])
        writer.writerow([sample_idx, start_dt.isoformat(sep=" "), end_dt.isoformat(sep=" "), f"{elapsed:.2f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal XAI methods on MedGemma-4b-it.")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=ORDINE_METODI + ["all"],
        help="XAI method to run, or 'all'.",
    )
    parser.add_argument("--sample-index", type=int, default=None, help="Single instance index (0..77).")
    parser.add_argument("--start", type=int, default=0, help="Start index when --sample-index is not set.")
    parser.add_argument("--end", type=int, default=77, help="Inclusive end index.")
    parser.add_argument("--output-dir", type=str, default="./output_pkl", help="Root directory for saving PKL outputs.")
    parser.add_argument("--dataset-json", type=str, default=URL_DATASET_DEFAULT, help="Local path or URL of the dataset JSON.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Hugging Face cache directory.")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (or HF_TOKEN env variable).")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already generated PKL files.")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    dataset = carica_annotazioni(args.dataset_json)
    model = MedGemmaVQA(cache_dir=args.cache_dir, hf_token=args.hf_token)

    methods = ORDINE_METODI if args.method == "all" else [args.method]
    indices = [args.sample_index] if args.sample_index is not None else list(range(args.start, args.end + 1))
    image_cache: dict = {}

    for method in methods:
        subfolder, pkl_pattern, csv_name, _ = REGISTRO_METODI[method]
        method_fn = carica_funzione_metodo(method)
        method_dir = out_root / subfolder
        method_dir.mkdir(parents=True, exist_ok=True)
        timings_csv = method_dir / csv_name

        for idx in indices:
            pkl_path = method_dir / pkl_pattern.format(i=idx)
            if args.skip_existing and pkl_path.exists():
                print(f"[SKIP] {method} ID={idx} already exists.", flush=True)
                continue

            print(f"[RUN] {method} — instance {idx}", flush=True)
            t0 = time.time()
            dt_start = datetime.datetime.now()

            img, question, options, gt, locs = carica_istanza(dataset, idx, image_cache)
            global_inputs = model.costruisci_global_inputs(idx, img, question, options, gt, locs)

            if method == "DIME":
                result = method_fn(model, global_inputs, dataset=dataset, cache_immagini=image_cache, seed=args.seed + idx)
            elif method in {"LIME", "Anchors", "MultiSHAP", "RISE"}:
                result = method_fn(model, global_inputs, seed=args.seed + idx)
            else:
                result = method_fn(model, global_inputs)

            with open(pkl_path, "wb") as f:
                pickle.dump(result, f)

            elapsed = time.time() - t0
            log_execution_time(timings_csv, idx, dt_start, datetime.datetime.now(), elapsed)
            print(f"[OK]  {method} ID={idx} saved in {elapsed:.1f}s -> {pkl_path}", flush=True)


if __name__ == "__main__":
    main()
