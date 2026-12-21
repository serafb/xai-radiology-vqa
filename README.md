# Valutazione Comparativa di Metodi XAI Multimodali per il Visual Question Answering in ambito Radiologico

> **Repository per il lavoro di Tesi di Laurea Magistrale**  
> Università degli Studi di Napoli Federico II — Scuola Politecnica e delle Scienze di Base  
> Corso di Laurea Magistrale in Ingegneria Informatica

Framework modulare in Python sviluppato per la valutazione sperimentale e il confronto quantitativo di **8 metodi di *Explainable Artificial Intelligence* (XAI)** applicati al modello Vision-Language **MedGemma-4b-it** nel task di *Visual Question Answering* (VQA) in ambito radiologico (dataset **RadiologyMC**).

## Metodi XAI inclusi

| # | Metodo | Tipologia | Output prodotti |
|---|---|---|---|
| 1 | **LIME** | Spiegazione locale perturbativa | Superpixel SLIC, attribuzioni testuali, ablazione multimodale |
| 2 | **Anchors** | Regole locali sufficienti | Ancora visuale (SLIC) e regola testuale |
| 3 | **MMCE** | Spiegazione controfattuale | Rimozione minimale di superpixel e parole, variazione probabilità |
| 4 | **SHAP** | Attribuzione (KernelSHAP) | Valori di Shapley visuali/testuali e ablazione top-feature |
| 5 | **MultiSHAP** | Interazione cross-modale | Matrice $I_{\mathrm{CCS}}$ patch ($7\times 7$) $\times$ parole |
| 6 | **MM-SHAP** | Attribuzione multimodale | Valori di Shapley e peso relativo immagine vs testo |
| 7 | **RISE** | Salienza visuale continua | Mappa di salienza, curve *Deletion*/*Insertion*, ablazione top-10% |
| 8 | **DIME** | Decomposizione multimodale | Contributi unimodali (UC) e interazioni multimodali (MI) |

## Struttura del repository

```text
xai-radiology-vqa/
├── 01_run_xai.py                  # [Fase 1] CLI per eseguire 1 o tutti gli 8 metodi XAI (GPU/HPC)
├── 02_run_analisi.py              # [Fase 2] CLI per generare tabelle e figure di confronto (CPU)
├── requirements.txt               # Dipendenze Python
├── LICENSE                        # Licenza MIT
├── src/                           # Moduli della pipeline (ordine logico 1 → 4)
│   ├── dataset.py                 # 1. Caricamento annotazioni RadiologyMC, immagini e maschere GT
│   ├── modello.py                 # 2. Wrapper MedGemma-4b-it e calcolo probabilità sulle opzioni
│   ├── metodi/                    # 3. Implementazioni modulari degli 8 metodi XAI
│   │   ├── lime_xai.py
│   │   ├── anchors_xai.py
│   │   ├── mmce_xai.py
│   │   ├── shap_xai.py
│   │   ├── multishap_xai.py
│   │   ├── mmshap_xai.py
│   │   ├── rise_xai.py
│   │   └── dime_xai.py
│   └── analisi/                   # 4. Valutazione, test statistici e visualizzazione
│       ├── metriche.py            # Precision, Recall, IoU, Coverage, top-q%, Wilson, Holm, Mann-Whitney, Wilcoxon
│       ├── estrazione.py          # Estrazione unificata dai file PKL e filtraggio GT <= 50%
│       ├── confronto.py           # Tabelle e grafici di valutazione e confronto
│       └── visualizza_istanza.py  # Output separati dei singoli metodi su una stessa istanza (es. ID=3)
└── notebooks/                     # Notebook interattivi (uno per metodo + analisi finale)
    ├── 01_LIME.ipynb
    ├── 02_Anchors.ipynb
    ├── 03_MMCE.ipynb
    ├── 04_SHAP.ipynb
    ├── 05_MultiSHAP.ipynb
    ├── 06_MM-SHAP.ipynb
    ├── 07_RISE.ipynb
    ├── 08_DIME.ipynb
    └── Analisi_e_confronto.ipynb
```

## Installazione

```bash
python -m venv .venv
source .venv/bin/activate        # su Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_md   # richiesto da Anchors (testo)
```

## 1. Esecuzione dei metodi XAI (GPU / HPC)

Per accedere a `google/medgemma-4b-it` è necessario un token Hugging Face (`HF_TOKEN`):

```bash
# Esempio: singolo metodo su una singola istanza (ideale per SLURM array job)
export HF_TOKEN="hf_..."
python 01_run_xai.py --metodo DIME --sample-index 3 --output-dir ./output_pkl

# Esempio: tutti gli 8 metodi sull'intero dataset (0..77)
python 01_run_xai.py --metodo tutti --start 0 --end 77 --output-dir ./output_pkl --skip-existing
```

Gli output vengono salvati in `./output_pkl/` nelle sottocartelle `01-LIME/` ... `08-DIME/` (un file `.pkl` per istanza e il relativo CSV dei tempi di esecuzione). Per eseguire e visualizzare una singola istanza in modo interattivo (anche su Google Colab) sono disponibili `notebooks/01_LIME.ipynb` ... `08_DIME.ipynb`.

## 2. Analisi quantitativa e generazione figure (CPU)

Una volta prodotti i file `.pkl`, l'intera pipeline di valutazione e visualizzazione può essere eseguita su CPU:

```bash
python 02_run_analisi.py --cartella-pkl ./output_pkl --output-dir ./risultati --istanza-esempio 3
```

Oppure in modo interattivo aprendo `notebooks/Analisi_e_confronto.ipynb`.

### Output prodotti da `02_run_analisi.py`
- **`tabelle/`** (CSV):
  - Composizione del campione sperimentale (filtro area GT $\le 50\%$) e accuratezza di MedGemma con IC di Wilson al 95%;
  - Coerenza visuale con la GT (metriche native `Precision`, `Recall`, `IoU`, `Coverage`, $\mathrm{IoU}_{\mathrm{caso}}$ e confronto normalizzato a parità di area `top-10%` con test di Wilcoxon appaiato e correzione di Holm);
  - Analisi per correttezza della risposta (test U di Mann--Whitney, $\delta$ di Cliff, test di Fisher e correzione di Holm);
  - Sovrapposizione spaziale tra metodi (`top-10%`), accordo di ranking testuale (correlazione di Spearman $\bar{\rho}$ su token comuni), sintesi multimodale e tempi mediani per istanza.
- **`grafici/`** (PNG 300 dpi + PDF vettoriale):
  - `topq10_iou_boxplot`, `correttezza_visuale_gt_confronto`, `sovrapposizione_heatmap_metodi`, `testo_accordo_ranking`, `multimodale_distribuzioni_per_metodo`, `tempi_per_metodo_boxplot`.
- **`figure_singoli_metodi/istanza_ID03/`**:
  - Immagine originale + GT + distribuzione di probabilità e output visuali/testuali/multimodali per ciascuno degli 8 metodi.

## Licenza

Questo progetto è distribuito con licenza **MIT** — vedi il file [LICENSE](LICENSE) per i dettagli.
