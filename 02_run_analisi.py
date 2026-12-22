#!/usr/bin/env python3
"""CLI per riprodurre tutte le tabelle e le figure di analisi a partire dai file PKL.

Esempio:
  python 02_run_analisi.py --cartella-pkl ./output_pkl --output-dir ./risultati --istanza-esempio 3
"""

import argparse
from pathlib import Path

from src.analisi.confronto import genera_analisi_completa
from src.analisi.estrazione import estrai_tutti_i_dati
from src.analisi.visualizza_istanza import visualizza_istanza_completa


def main() -> None:
    parser = argparse.ArgumentParser(description="Generazione tabelle e figure di analisi dai file PKL.")
    parser.add_argument("--cartella-pkl", type=str, required=True, help="Cartella contenente le sottocartelle 01-LIME ... 08-DIME.")
    parser.add_argument("--output-dir", type=str, default="./risultati", help="Cartella di destinazione per tabelle e grafici.")
    parser.add_argument("--n-istanze", type=int, default=78, help="Numero totale di istanze nel dataset (default: 78).")
    parser.add_argument("--soglia-gt", type=float, default=0.50, help="Soglia massima di area GT ammessa (default: 0.50).")
    parser.add_argument("--istanza-esempio", type=int, default=3, help="Indice dell'istanza per le figure dei singoli metodi (default: 3).")
    parser.add_argument(
        "--solo-istanza",
        action="store_true",
        help="Genera solo le figure dei metodi disponibili per --istanza-esempio, saltando tabelle e grafici comparativi.",
    )
    args = parser.parse_args()

    root_pkl = Path(args.cartella_pkl)
    out_dir = Path(args.output_dir)

    if args.solo_istanza:
        print(f"Generazione figure dei metodi disponibili sull'istanza ID={args.istanza_esempio}...", flush=True)
        visualizza_istanza_completa(root_pkl, out_dir / "figure_singoli_metodi", sample_id=args.istanza_esempio)
        print(f"\nCompletato! Output salvati in: {(out_dir / 'figure_singoli_metodi').resolve()}", flush=True)
        return

    print("1/3 Estrazione metriche e maschere dai file PKL...", flush=True)
    dati = estrai_tutti_i_dati(root_pkl, n_istanze=args.n_istanze, soglia_esclusione_gt=args.soglia_gt)
    n_tot = len(dati["istanze"])
    n_ok = int(dati["istanze"]["Analizzata"].sum())
    print(f"    Istanze caricate: {n_tot} | Analizzate (area GT <= {args.soglia_gt*100:.0f}%): {n_ok}", flush=True)

    print("2/3 Generazione tabelle e grafici di confronto...", flush=True)
    genera_analisi_completa(dati, out_dir)

    print(f"3/3 Generazione figure dei singoli metodi sull'istanza ID={args.istanza_esempio}...", flush=True)
    visualizza_istanza_completa(root_pkl, out_dir / "figure_singoli_metodi", sample_id=args.istanza_esempio)

    print(f"\nCompletato! Output salvati in: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
