#!/usr/bin/env python3
"""CLI to reproduce all evaluation tables and figures from serialized PKL outputs.

Examples:
  # Run using a JSON configuration file
  python 02_run_analysis.py --config config.json

  # Full comparative analysis + single-instance figures via CLI flags
  python 02_run_analysis.py --pkl-dir ./output_pkl --output-dir ./results --example-instance 3

  # Single-instance qualitative figures only (works even with a single XAI method)
  python 02_run_analysis.py --config config.json --example-instance 3 --single-instance
"""

import argparse
import json
from pathlib import Path

from src.analysis.comparison import generate_full_analysis
from src.analysis.extraction import extract_all_data
from src.analysis.visualize_instance import visualize_full_instance


def load_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation tables and figures from XAI PKL outputs.")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON configuration file (e.g., config.json).")
    parser.add_argument("--pkl-dir", type=str, default=None, help="Directory containing method subfolders (01-LIME ... 08-DIME).")
    parser.add_argument("--output-dir", type=str, default=None, help="Destination directory for tables and figures.")
    parser.add_argument("--n-instances", type=int, default=None, help="Total number of instances in the dataset (default: 78).")
    parser.add_argument("--gt-threshold", type=float, default=None, help="Maximum allowed GT area fraction (default: 0.50).")
    parser.add_argument("--example-instance", type=int, default=None, help="Instance index for single-method qualitative figures (default: 3).")
    parser.add_argument(
        "--single-instance",
        action="store_true",
        help="Generate only qualitative figures for available methods on --example-instance, skipping comparative tables and charts.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    an_cfg = cfg.get("analysis", {})

    pkl_dir = args.pkl_dir or an_cfg.get("pkl_dir")
    if not pkl_dir:
        parser.error("Either --pkl-dir or --config (with analysis.pkl_dir) must be provided.")

    output_dir = args.output_dir or an_cfg.get("output_dir", "./results")
    n_instances = args.n_instances if args.n_instances is not None else int(ds_cfg.get("n_instances", 78))
    gt_threshold = args.gt_threshold if args.gt_threshold is not None else float(an_cfg.get("gt_threshold", 0.50))
    top_q = float(an_cfg.get("top_q", 0.10))
    example_instance = args.example_instance if args.example_instance is not None else int(an_cfg.get("example_instance", 3))

    pkl_root = Path(pkl_dir)
    out_dir = Path(output_dir)

    if args.single_instance:
        print(f"Generating qualitative figures for available methods on instance ID={example_instance}...", flush=True)
        visualize_full_instance(pkl_root, out_dir / "single_method_figures", sample_id=example_instance)
        print(f"\nDone! Outputs saved to: {(out_dir / 'single_method_figures').resolve()}", flush=True)
        return

    print("1/3 Extracting metrics and masks from PKL files...", flush=True)
    data = extract_all_data(
        pkl_root, n_instances=n_instances, gt_exclusion_threshold=gt_threshold, q_top=top_q
    )
    n_tot = len(data["instances"])
    n_ok = int(data["instances"]["Analyzed"].sum())
    print(f"    Loaded instances: {n_tot} | Analyzed (GT area <= {gt_threshold * 100:.0f}%): {n_ok}", flush=True)

    print("2/3 Generating comparative tables and charts...", flush=True)
    generate_full_analysis(data, out_dir)

    print(f"3/3 Generating single-method figures on instance ID={example_instance}...", flush=True)
    visualize_full_instance(pkl_root, out_dir / "single_method_figures", sample_id=example_instance)

    print(f"\nDone! Outputs saved to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
