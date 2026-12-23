# Explainable AI for Radiological Visual Question Answering

> **English** | [Italiano](README.it.md)

### Implementation and Comparative Evaluation of XAI Methods for Vision-Language Models

> **Master's Thesis Project in Computer Engineering**\
> Università degli Studi di Napoli Federico II — Scuola Politecnica e delle Scienze di Base

A modular **Python** framework for applying and comparatively evaluating **eight Explainable Artificial Intelligence (XAI) methods** on the **MedGemma-4b-it** Vision-Language model in radiological *Visual Question Answering* (VQA).

The architecture decouples GPU/HPC explanation generation from CPU-based quantitative evaluation, statistical comparison, and qualitative visualization against clinical Ground Truth annotations from **RadiologyMC**.

---

## Model and Dataset

### Vision-Language Model

Experiments use **MedGemma-4b-it** ([google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)), a medical Vision-Language model from Google's MedGemma family, queried on multiple-choice radiological VQA tasks via a dedicated probabilistic wrapper (`src/modello.py`). Model weights are not bundled in this repository and are downloaded automatically from Hugging Face Hub on first run (cached locally via `--cache-dir` or `HF_HOME`) using an authorized `HF_TOKEN`.

### RadiologyMC Dataset

Evaluation is performed on **RadiologyMC** ([serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)), built from *Radiology Masterclass* quizzes across four macro-areas (*Chest X-ray*, *Abdominal X-ray*, *CT Brain*, *Trauma X-ray*) with expert-annotated Ground Truth (GT) bounding boxes:

* **Initial sample:** 78 annotated instances across 11 quiz categories.
* **Evaluated sample:** 64 instances (excluding 14 instances whose GT bounding-box union exceeds 50% of the image area).

Images and annotations are hosted separately and downloaded automatically on demand by `src/dataset.py` (or loaded from a local JSON file via `--dataset-json`).

---

## Implemented XAI Methods

All eight methods are integrated with **MedGemma-4b-it** through the same probabilistic VQA interface:

| \# | Method | Approach | Reference | Implementation | Main Outputs |
| --- | --- | --- | --- | --- | --- |
| 1 | **LIME** | Perturbative local explanation | [marcotcr/lime](https://github.com/marcotcr/lime) | Integration & extension | SLIC superpixels, textual attributions, and multimodal ablation |
| 2 | **Anchors** | Locally sufficient rules | [SeldonIO/alibi](https://github.com/SeldonIO/alibi) | Integration & extension | Visual anchors, textual rules, and anchor-removal stability analysis |
| 3 | **MMCE** | Counterfactual explanation | [Wachter et al. (2017)](https://arxiv.org/abs/1711.00399) | Original development | Greedy progressive perturbation of superpixels and words, prediction flip analysis |
| 4 | **SHAP** | Shapley value-based attribution | [shap/shap](https://github.com/shap/shap) | Integration & extension | Visual and textual attributions, multimodal ablation |
| 5 | **MultiSHAP** | Cross-modal interaction analysis | [WGLab/MultiSHAP](https://github.com/WGLab/MultiSHAP) | Reimplementation | Patch–word interaction matrix ($I_{\mathrm{CCS}}$) via Monte Carlo sampling |
| 6 | **MM-SHAP** | Multimodal attribution | [jornjan/mmshap-XAI2024](https://github.com/jornjan/mmshap-XAI2024) | Integration | Visual and textual attributions, relative modality importance ($V\text{-SHAP}$ / $T\text{-SHAP}$) |
| 7 | **RISE** | Perturbative visual saliency | [eclique/RISE](https://github.com/eclique/RISE) | Reimplementation | Saliency map, Deletion/Insertion curves (AUC), and top-10% ablation |
| 8 | **DIME** | Multimodal decomposition | [pliang279/MultimodalExplanation](https://github.com/pliang279/MultimodalExplanation) | Reimplementation | Unimodal contributions (UC) and multimodal interactions (MI) |

### Adaptations and Multimodal Extensions

Summary of the VQA adaptation strategy and extensions introduced per method (`✓` = yes, `✗` = no, `—` = not applicable):

| Method | Imported Library | Development | VQA Adaptation | Visual | Text | Native Multimodal Evaluation | Multimodal Extension |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **Anchors** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MMCE** | ✗ | Original | ✓ | ✓ | ✓ | ✓ | — |
| **SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MultiSHAP** | ✗ | Reimplementation | ✓ | ✓ | ✓ | ✓ | — |
| **MM-SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✓ | — |
| **RISE** | ✗ | Reimplementation | ✓ | ✓ | ✗ | ✗ | ✗ |
| **DIME** | ✗ | Reimplementation | ✓ | ✓ | ✓ | ✓ | — |

The custom multimodal extensions consist of individual and joint visual/textual ablation analyses for **LIME** and **SHAP**, and anchor-removal stability tests for **Anchors**; **RISE** additionally includes Deletion/Insertion fidelity curves and top-10% visual ablation.

---

## Evaluation Methodology

### Visual Consistency with Ground Truth

| Metric | Description |
| --- | --- |
| **Precision** | Fraction of pixels selected by the method belonging to the Ground Truth |
| **Recall** | Fraction of the Ground Truth covered by the explanation |
| **IoU** | Ratio between the intersection and union of the selected and annotated regions |
| **Coverage** | Fraction of the total image area selected by the method |

Because native masks vary in size, methods with continuous visual scores are also compared at **equal selected area (`top-10%` of pixels)** against the theoretical random baseline ($\mathrm{IoU}_{\mathrm{random}}$).

### Statistical Comparisons and Multimodal Analysis

* **Method comparison (`top-10%`):** paired Wilcoxon signed-rank test with rank-biserial correlation and sequential Holm correction.
* **Answer correctness:** Mann–Whitney U test (Cliff's $\delta$), Fisher's exact test for proportions, and Holm correction between correct and incorrect predictions.
* **Textual agreement:** per-instance normalization and Spearman's rank correlation ($\bar{\rho}$) on common tokens ($\ge 5$).
* **Multimodal analysis and timings:** aggregation of native quantities (MM-SHAP shares, LIME/SHAP ablations, MMCE counterfactuals, RISE ablation, MultiSHAP/DIME interactions) and per-instance execution time distributions.

---

## Framework Architecture

* **Phase 1 (GPU / HPC):** loads dataset and MedGemma-4b-it, executes the selected XAI method(s), and serializes per-instance explanations (`.pkl`) and execution timings (`.csv`).
* **Phase 2 (CPU):** extracts and filters instances (`GT ≤ 50%`), computes spatial/statistical metrics, and generates comparative tables, charts, and single-instance qualitative figures directly from the saved `.pkl` files.

```mermaid
flowchart TD
    subgraph Input["Data & Model"]
        D[("RadiologyMC Dataset<br/>(dataset.py)")]
        M["MedGemma-4b-it<br/>(modello.py)"]
    end

    subgraph Phase1["Phase 1: Explanation Generation (GPU / HPC)"]
        CLI1["01_run_xai.py"]
        subgraph XAI["XAI_Methods"]
            METHODS["• lime_xai.py<br/>• anchors_xai.py<br/>• mmce_xai.py<br/>• shap_xai.py<br/>• multishap_xai.py<br/>• mmshap_xai.py<br/>• rise_xai.py<br/>• dime_xai.py"]
        end
    end

    subgraph Storage["Intermediate Outputs"]
        PKL[/"Explanations (.pkl)<br/>Timings (.csv)"/]
    end

    subgraph Phase2["Phase 2: Analysis & Evaluation (CPU)"]
        CLI2["02_run_analysis.py"]
        EXT["Extraction & Filtering<br/>(estrazione.py)"]
        CONF["Metrics & Comparison<br/>(confronto.py, metriche.py)"]
        VIS["Instance Visualization<br/>(visualizza_istanza.py)"]
    end

    subgraph Output["Final Results"]
        TAB[/"Comparative Tables<br/>(.csv)"/]
        CHART[/"Comparison Charts<br/>(.png, .pdf)"/]
        FIG[/"Qualitative Figures<br/>(.png, .pdf)"/]
    end

    D --> CLI1
    M --> CLI1
    CLI1 --> METHODS
    METHODS --> PKL
    PKL --> CLI2
    CLI2 --> EXT
    EXT --> CONF
    CLI2 --> VIS
    CONF --> TAB
    CONF --> CHART
    VIS --> FIG

    style METHODS text-align:left
```

---

## Repository Structure

```text
xai-radiology-vqa/
│
├── 01_run_xai.py                  # CLI for XAI explanation generation (GPU / HPC)
├── 02_run_analysis.py             # CLI for quantitative analysis and visualization (CPU)
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── README.md                      # Documentation (English)
├── README.it.md                   # Documentation (Italian)
│
├── src/
│   ├── dataset.py                 # RadiologyMC loader and GT masks
│   ├── modello.py                 # MedGemma-4b-it probabilistic VQA wrapper
│   ├── metodi/                    # 8 XAI method implementations
│   └── analisi/                   # Extraction, metrics, statistical comparison, visualization
│
└── notebooks/
    ├── 01_LIME.ipynb ... 08_DIME.ipynb
    └── Analisi_e_confronto.ipynb
```

---

## Installation

```bash
git clone <REPOSITORY_URL>
cd xai-radiology-vqa

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Configure an authorized Hugging Face token for [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it):

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
```

---

## Usage

### 1. XAI Explanation Generation (GPU / HPC)

Run a single method on a single instance (suitable for SLURM array jobs):

```bash
python 01_run_xai.py \
    --method DIME \
    --sample-index 3 \
    --output-dir ./output_pkl
```

Run all eight methods across the entire dataset (skipping existing outputs):

```bash
python 01_run_xai.py \
    --method all \
    --start 0 \
    --end 77 \
    --output-dir ./output_pkl \
    --skip-existing
```

Outputs are stored in per-method subfolders (`01-LIME/` … `08-DIME/`) as `.pkl` files and `*_execution_times.csv`.

### 2. Quantitative Analysis and Visualization (CPU)

Run the full comparative evaluation and generate qualitative figures for `--example-instance`:

```bash
python 02_run_analysis.py \
    --pkl-dir ./output_pkl \
    --output-dir ./results \
    --example-instance 3
```

Results are saved in `tabelle/` (`.csv`), `grafici/` (`.png`, `.pdf`), and `figure_singoli_metodi/` (`.png`, `.pdf`).

To visualize a single instance when only one (or a subset of) method(s) has been executed:

```bash
python 02_run_analysis.py \
    --pkl-dir ./output_pkl \
    --output-dir ./results \
    --example-instance 3 \
    --single-instance
```

### 3. Interactive Notebooks

The `notebooks/` directory contains Jupyter notebooks used for **framework development, prototyping, and rapid testing**:

* `01_LIME.ipynb` – `08_DIME.ipynb`: standalone interactive examples for each XAI method on individual instances.
* `Analisi_e_confronto.ipynb`: interactive version of the quantitative analysis pipeline.

For full, reproducible batch runs, use the CLI scripts `01_run_xai.py` and `02_run_analysis.py`.

---

## License

This project is distributed under the **MIT** License — see [LICENSE](LICENSE) for details.
