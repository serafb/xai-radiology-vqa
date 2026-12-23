#!/usr/bin/env python3
"""CLI to reproduce all evaluation tables and figures from serialized PKL outputs.

Examples:
  # Full comparative analysis + single-instance figures
  python 02_run_analysis.py --pkl-dir ./output_pkl --output-dir ./results --example-instance 3

  # Single-instance qualitative figures only (works even with a single XAI method)
  python 02_run_analysis.py --pkl-dir ./output_pkl --output-dir ./results --example-instance 3 --single-instance
"""

import argparse
from pathlib import Path

from src.analisi.confronto import genera_analisi_completa
from src.analisi.estrazione import estrai_tutti_i_dati
from src.analisi.visualizza_istanza import visualizza_istanza_completa


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation tables and figures from XAI PKL outputs.")
    parser.add_argument("--pkl-dir", type=str, required=True, help="Directory containing method subfolders (01-LIME ... 08-DIME).")
    parser.add_argument("--output-dir", type=str, default="./results", help="Destination directory for tables and figures.")
    parser.add_argument("--n-instances", type=int, default=78, help="Total number of instances in the dataset (default: 78).")
    parser.add_argument("--gt-threshold", type=float, default=0.50, help="Maximum allowed GT area fraction (default: 0.50).")
    parser.add_argument("--example-instance", type=int, default=3, help="Instance index for single-method qualitative figures (default: 3).")
    parser.add_argument(
        "--single-instance",
        action="store_true",
        help="Generate only qualitative figures for available methods on --example-instance, skipping comparative tables and charts.",
    )
    args = parser.parse_args()

    pkl_root = Path(args.pkl_dir)
    out_dir = Path(args.output_dir)

    if args.single_instance:
        print(f"Generating qualitative figures for available methods on instance ID={args.example_instance}...", flush=True)
        visualizza_istanza_completa(pkl_root, out_dir / "figure_singoli_metodi", sample_id=args.example_instance)
        print(f"\nDone! Outputs saved to: {(out_dir / 'figure_singoli_metodi').resolve()}", flush=True)
        return

    print("1/3 Extracting metrics and masks from PKL files...", flush=True)
    data = estrai_tutti_i_dati(pkl_root, n_istanze=args.n_instances, soglia_esclusione_gt=args.gt_threshold)
    n_tot = len(data["istanze"])
    n_ok = int(data["istanze"]["Analizzata"].sum())
    print(f"    Loaded instances: {n_tot} | Analyzed (GT area <= {args.gt_threshold * 100:.0f}%): {n_ok}", flush=True)

    print("2/3 Generating comparative tables and charts...", flush=True)
    genera_analisi_completa(data, out_dir)

    print(f"3/3 Generating single-method figures on instance ID={args.example_instance}...", flush=True)
    visualizza_istanza_completa(pkl_root, out_dir / "figure_singoli_metodi", sample_id=args.example_instance)

    print(f"\nDone! Outputs saved to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
