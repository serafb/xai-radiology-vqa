#!/usr/bin/env python3
"""CLI unificata per eseguire uno o tutti gli 8 metodi XAI su MedGemma-4b-it / RadiologyMC.

Esempi:
  # Singolo metodo su una singola istanza (es. SLURM array job)
  HF_TOKEN=hf_xxx python 01_run_xai.py --metodo DIME --sample-index 3 --output-dir ./output_pkl

  # Tutti gli 8 metodi sull'intero dataset (0..77)
  HF_TOKEN=hf_xxx python 01_run_xai.py --metodo tutti --start 0 --end 77 --output-dir ./output_pkl --skip-existing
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


def registra_tempo(csv_path: Path, sample_idx: int, inizio, fine, elapsed: float) -> None:
    nuovo = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuovo:
            w.writerow(["sample_index", "start_time", "end_time", "elapsed_seconds"])
        w.writerow([sample_idx, inizio.isoformat(sep=" "), fine.isoformat(sep=" "), f"{elapsed:.2f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Esecuzione dei metodi XAI multimodali su MedGemma-4b-it.")
    parser.add_argument(
        "--metodo",
        type=str,
        required=True,
        choices=ORDINE_METODI + ["tutti"],
        help="Metodo XAI da eseguire oppure 'tutti'.",
    )
    parser.add_argument("--sample-index", type=int, default=None, help="Singolo indice di istanza (0..77).")
    parser.add_argument("--start", type=int, default=0, help="Indice iniziale se --sample-index non e' impostato.")
    parser.add_argument("--end", type=int, default=77, help="Indice finale inclusivo.")
    parser.add_argument("--output-dir", type=str, default="./output_pkl", help="Cartella radice di salvataggio PKL.")
    parser.add_argument("--dataset-json", type=str, default=URL_DATASET_DEFAULT, help="Path locale o URL del JSON.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Cartella cache Hugging Face.")
    parser.add_argument("--hf-token", type=str, default=None, help="Token Hugging Face (o variabile HF_TOKEN).")
    parser.add_argument("--seed", type=int, default=42, help="Seed base per riproducibilita'.")
    parser.add_argument("--skip-existing", action="store_true", help="Salta i PKL gia' esistenti.")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    dataset = carica_annotazioni(args.dataset_json)
    modello = MedGemmaVQA(cache_dir=args.cache_dir, hf_token=args.hf_token)

    metodi = ORDINE_METODI if args.metodo == "tutti" else [args.metodo]
    indici = [args.sample_index] if args.sample_index is not None else list(range(args.start, args.end + 1))
    cache_immagini: dict = {}

    for metodo in metodi:
        sottocartella, pattern_pkl, nome_csv, _ = REGISTRO_METODI[metodo]
        fn_metodo = carica_funzione_metodo(metodo)
        dir_metodo = out_root / sottocartella
        dir_metodo.mkdir(parents=True, exist_ok=True)
        csv_tempi = dir_metodo / nome_csv

        for idx in indici:
            pkl_path = dir_metodo / pattern_pkl.format(i=idx)
            if args.skip_existing and pkl_path.exists():
                print(f"[SKIP] {metodo} ID={idx} gia' presente.", flush=True)
                continue

            print(f"[RUN] {metodo} — istanza {idx}", flush=True)
            t0 = time.time()
            dt_start = datetime.datetime.now()

            img, domanda, opzioni, gt, locs = carica_istanza(dataset, idx, cache_immagini)
            global_inputs = modello.costruisci_global_inputs(idx, img, domanda, opzioni, gt, locs)

            if metodo == "DIME":
                risultato = fn_metodo(modello, global_inputs, dataset=dataset, cache_immagini=cache_immagini, seed=args.seed + idx)
            elif metodo in {"LIME", "Anchors", "MultiSHAP", "RISE"}:
                risultato = fn_metodo(modello, global_inputs, seed=args.seed + idx)
            else:
                risultato = fn_metodo(modello, global_inputs)

            with open(pkl_path, "wb") as f:
                pickle.dump(risultato, f)

            elapsed = time.time() - t0
            registra_tempo(csv_tempi, idx, dt_start, datetime.datetime.now(), elapsed)
            print(f"[OK]  {metodo} ID={idx} salvato in {elapsed:.1f}s -> {pkl_path}", flush=True)


if __name__ == "__main__":
    main()
