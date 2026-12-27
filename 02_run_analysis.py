#!/usr/bin/env python3
"""CLI to reproduce all evaluation tables and figures from serialized PKL outputs.

Examples:
  # Run using a JSON configuration file
  python 02_run_analysis.py --config config.json

  # Full comparative analysis + single-instance figures via CLI flags
  python 02_run_analysis.py --pkl-dir ./output_pkl --output-dir ./results --example-instance 3

  # Regenerate qualitative figures only (single instance, subset, range, or all instances)
  python 02_run_analysis.py --config config.json --figures-only --instances 3,10,25
  python 02_run_analysis.py --config config.json --figures-only --instances all --method DIME
"""

import argparse
import json
from pathlib import Path

from src.analysis.comparison import generate_full_analysis
from src.analysis.extraction import extract_all_data
from src.analysis.visualize_instance import visualize_full_instance
from src.methods import METHOD_ORDER


def load_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_instances(spec: str, n_instances: int) -> list[int]:
    """Parse 'all', comma-separated indices ('3,10,25'), or ranges ('0-10')."""
    if spec.strip().lower() == "all":
        return list(range(n_instances))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation tables and figures from XAI PKL outputs.")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON configuration file (e.g., config.json).")
    parser.add_argument("--pkl-dir", type=str, default=None, help="Directory containing method subfolders (01-LIME ... 08-DIME).")
    parser.add_argument("--output-dir", type=str, default=None, help="Destination directory for tables and figures.")
    parser.add_argument("--n-instances", type=int, default=None, help="Total number of instances in the dataset (default: 78).")
    parser.add_argument("--gt-threshold", type=float, default=None, help="Maximum allowed GT area fraction (default: 0.50).")
    parser.add_argument("--example-instance", type=int, default=None, help="Single instance index for qualitative figures (default: 3).")
    parser.add_argument(
        "--instances",
        type=str,
        default=None,
        help="Instances to visualize from PKLs: 'all', comma list ('3,10,25'), or range ('0-10'). Overrides --example-instance.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["all"] + METHOD_ORDER,
        help="Filter qualitative figures to a specific XAI method (default: all).",
    )
    parser.add_argument(
        "--figures-only",
        "--single-instance",
        dest="figures_only",
        action="store_true",
        help="Generate only per-instance qualitative figures from PKL files, skipping comparative tables and charts.",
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
    target_instances = parse_instances(args.instances, n_instances) if args.instances else [example_instance]
    selected_methods = None if args.method == "all" else [args.method]

    pkl_root = Path(pkl_dir)
    out_dir = Path(output_dir)
    fig_dir = out_dir / "single_method_figures"

    def _run_figures() -> None:
        for sid in target_instances:
            try:
                visualize_full_instance(pkl_root, fig_dir, sample_id=sid, methods=selected_methods)
            except FileNotFoundError as exc:
                print(f"    [SKIP] {exc}", flush=True)

    if args.figures_only:
        print(
            f"Generating qualitative figures from PKLs for {len(target_instances)} instance(s) "
            f"(method={args.method})...",
            flush=True,
        )
        _run_figures()
        print(f"\nDone! Outputs saved to: {fig_dir.resolve()}", flush=True)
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

    print(
        f"3/3 Generating qualitative figures for {len(target_instances)} instance(s) "
        f"(method={args.method})...",
        flush=True,
    )
    _run_figures()

    print(f"\nDone! Outputs saved to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
