# Explainable AI for Radiological Visual Question Answering

> [Italiano](README.md) | **English**

**Implementation and Comparative Evaluation of XAI Methods for Vision-Language Models**

> **Master's Thesis Project in Computer Engineering**\
> Università degli Studi di Napoli Federico II, Scuola Politecnica e delle Scienze di Base

A modular **Python** framework for applying and comparatively evaluating **eight Explainable Artificial Intelligence (XAI) methods**, including **MMCE**, an original multimodal counterfactual method developed from scratch, on the **MedGemma-4b-it** Vision-Language model in radiological *Visual Question Answering* (VQA).

The architecture decouples GPU/HPC explanation generation from CPU-based quantitative evaluation, statistical comparison, and qualitative visualization against clinical Ground Truth annotations from **RadiologyMC**.

---

## Table of Contents

* [Key Contributions](#key-contributions)
* [Model and Dataset](#model-and-dataset)
* [Implemented XAI Methods](#implemented-xai-methods)
* [Example Outputs](#example-outputs)
* [Evaluation Methodology](#evaluation-methodology)
* [Framework Architecture](#framework-architecture)
* [Repository Structure](#repository-structure)
* [Installation](#installation)
* [Usage](#usage)
* [License](#license)

---

## Key Contributions

* **Construction and annotation of the RadiologyMC dataset:** collection, structuring, and manual Ground Truth bounding-box annotation via Label Studio from *Radiology Masterclass* quizzes ([serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)).
* **Modular framework for eight XAI methods on radiological VQA:** unified probabilistic interface (`src/model.py`, `src/methods/`) applying eight explainability approaches to MedGemma-4b-it on multiple-choice radiological questions.
* **Integration, adaptation, and reimplementation:** integration and multimodal extension of existing libraries (**LIME**, **Anchors**, **SHAP**), VQA integration (**MM-SHAP**), and independent reimplementation of literature algorithms (**MultiSHAP**, **RISE**, **DIME**).
* **Original development of MMCE:** design and from-scratch implementation of *Minimal Multimodal Counterfactual Explanations* (`src/methods/mmce_xai.py`), a multimodal counterfactual method based on greedy progressive perturbation of image superpixels and question tokens.
* **Comparative evaluation methodology:** CPU-based quantitative protocol (`src/analysis/`) combining Ground Truth spatial metrics (native and equal-area `top-10%`), non-parametric statistical tests (Wilcoxon, Mann-Whitney U, Fisher with Holm correction), cross-method visual/textual agreement, and multimodal analysis.
* **Decoupled GPU/HPC and CPU architecture:** clean separation between GPU explanation generation with on-disk serialization (`01_run_xai.py`, `.pkl` and `.csv`) and reproducible CPU-based evaluation and visualization (`02_run_analysis.py`).
* **Configurable reproducibility:** centralized experimental configuration via `config.json` (with CLI flag overrides) alongside interactive notebooks for rapid prototyping on Google Colab (`notebooks/`).

---

## Model and Dataset

### Vision-Language Model

Experiments use **MedGemma-4b-it** ([google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)), a medical Vision-Language model from Google's MedGemma family, queried on multiple-choice radiological VQA tasks via a dedicated probabilistic wrapper (`src/model.py`). Model weights are not bundled in this repository and are downloaded automatically from Hugging Face Hub on first run (cached locally via `--cache-dir` or `HF_HOME`) using an authorized `HF_TOKEN`.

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
| 3 | **MMCE\*** | Counterfactual explanation | [Wachter et al. (2017)](https://arxiv.org/abs/1711.00399) | **Original development** | Greedy progressive perturbation of superpixels and words, prediction flip analysis |
| 4 | **SHAP** | Shapley value-based attribution | [shap/shap](https://github.com/shap/shap) | Integration & extension | Visual and textual attributions, multimodal ablation |
| 5 | **MultiSHAP** | Cross-modal interaction analysis | [WGLab/MultiSHAP](https://github.com/WGLab/MultiSHAP) | Reimplementation | Patch–word interaction matrix ($I_{\mathrm{CCS}}$) via Monte Carlo sampling |
| 6 | **MM-SHAP** | Multimodal attribution | [jornjan/mmshap-XAI2024](https://github.com/jornjan/mmshap-XAI2024) | Integration | Visual and textual attributions, relative modality importance ($V\text{-SHAP}$ / $T\text{-SHAP}$) |
| 7 | **RISE** | Perturbative visual saliency | [eclique/RISE](https://github.com/eclique/RISE) | Reimplementation | Saliency map, Deletion/Insertion curves (AUC), and top-10% ablation |
| 8 | **DIME** | Multimodal decomposition | [lvyiwei1/DIME](https://github.com/lvyiwei1/DIME) | Reimplementation | Unimodal contributions (UC) and multimodal interactions (MI) |

> **\*MMCE (*Minimal Multimodal Counterfactual Explanations*)** is an original multimodal counterfactual method designed and implemented from scratch in this work. While inspired by the general counterfactual minimality principle introduced by Wachter et al. (2017), it introduces a dedicated greedy algorithmic procedure for VQA that progressively perturbs SLIC image superpixels and question tokens until inducing a prediction flip in the model.

### Adaptations and Multimodal Extensions

Summary of the VQA adaptation strategy and extensions introduced per method (`✓` = yes, `✗` = no, `—` = not applicable):

| Method | Imported Library | Development | VQA Adaptation | Visual | Text | Native Multimodal Evaluation | Multimodal Extension |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **Anchors** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MMCE\*** | ✗ | **Original** | ✓ | ✓ | ✓ | ✓ | ✗ |
| **SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MultiSHAP** | ✗ | Reimplementation | ✓ | ✓ | ✓ | ✓ | ✗ |
| **MM-SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✗ |
| **RISE** | ✗ | Reimplementation | ✓ | ✓ | ✗ | ✗ | — |
| **DIME** | ✗ | Reimplementation | ✓ | ✓ | ✓ | ✓ | ✗ |

The custom multimodal extensions consist of individual and joint visual/textual ablation analyses for **LIME** and **SHAP**, and anchor-removal stability tests for **Anchors**; **RISE** additionally includes Deletion/Insertion fidelity curves and top-10% visual ablation.

---

## Example Outputs

Below are sample outputs produced directly by `02_run_analysis.py` on the **RadiologyMC** benchmark (`N = 64` evaluated instances).

### Single-Instance Qualitative Walkthrough: Instance #3 (*Abdominal X-ray*)

**Input (Query & Clean Image)**

| Field | Value |
| --- | --- |
| **Input Image** | <img src="docs/examples/methods/00_input_clean.png" alt="Instance 3 clean Abdominal X-ray without bounding boxes" width="170"> |
| **Question** | *"Patient with abdominal pain, vomiting, and constipation. What is the radiological diagnosis?"* |
| **Options** | A. Caecal volvulus, B. Sigmoid volvulus, C. Small bowel obstruction, D. Perforation, E. Normal |

**Ground Truth, Clinical Explanation & Model Prediction**

| Field | Value |
| --- | --- |
| **Ground Truth** | **Caecal volvulus** |
| **Ground Truth Bounding Boxes** | <img src="docs/examples/methods/00_gt_boxes.png" alt="Instance 3 Abdominal X-ray with clinical Ground Truth bounding boxes" width="170"> |
| **Explanation (RadiologyMC)** | *"The large bowel is massively dilated, the caecal pole is displaced and the right iliac fossa (RIF) is devoid of bowel gas. These are typical appearances of caecal volvulus."* |
| **MedGemma-4b-it Prediction** | **Small bowel obstruction** (`85.2%`), followed by *Sigmoid volvulus* (`14.8%`) |

<p align="center">
  <img src="docs/examples/methods/00_pred_probs.png" alt="Probability distribution predicted by MedGemma-4b-it on Instance 3" width="65%">
  <br/>
  <em>Probability distribution predicted by MedGemma-4b-it across the five answer options.</em>
</p>

#### Method-by-Method Outputs (1–8: Visual, Textual & Multimodal Analysis)

Each method is shown in order (`1`–`8`), displaying its visual explanation (green box = clinical Ground Truth), textual attributions (where applicable), and native multimodal output or custom multimodal/fidelity extension:

| # | Method | Visual | Textual | Multimodal |
| :-: | --- | :---: | :---: | :---: |
| **1** | **LIME** | <img src="docs/examples/methods/01_LIME_visual.png" alt="LIME visual" width="210"> | <img src="docs/examples/methods/01_LIME_textual.png" alt="LIME textual" width="250"> | <img src="docs/examples/methods/01_LIME_multimodal.png" alt="LIME multimodal ablation" width="250"><br/>*Custom visual/textual ablation* |
| **2** | **Anchors** | <img src="docs/examples/methods/02_Anchors_visual.png" alt="Anchors visual" width="210"> | <img src="docs/examples/methods/02_Anchors_textual.png" alt="Anchors textual rule" width="250"> | <img src="docs/examples/methods/02_Anchors_multimodal.png" alt="Anchors visual vs textual confidence" width="250"><br/>*Visual vs. textual anchor confidence* |
| **3** | **MMCE** | <img src="docs/examples/methods/03_MMCE_visual.png" alt="MMCE visual" width="210"> | <img src="docs/examples/methods/03_MMCE_textual.png" alt="MMCE textual" width="250"> | <img src="docs/examples/methods/03_MMCE_multimodal.png" alt="MMCE multimodal" width="250"><br/>*Visual vs. textual counterfactual flip* |
| **4** | **SHAP** | <img src="docs/examples/methods/04_SHAP_visual.png" alt="SHAP visual" width="210"> | <img src="docs/examples/methods/04_SHAP_textual.png" alt="SHAP textual" width="250"> | <img src="docs/examples/methods/04_SHAP_multimodal.png" alt="SHAP multimodal ablation" width="250"><br/>*Custom visual/textual ablation* |
| **5** | **MultiSHAP** | <img src="docs/examples/methods/05_MultiSHAP_visual.png" alt="MultiSHAP visual" width="210"> | <img src="docs/examples/methods/05_MultiSHAP_textual.png" alt="MultiSHAP textual" width="250"> | <img src="docs/examples/methods/05_MultiSHAP_multimodal.png" alt="MultiSHAP multimodal" width="250"><br/>*Patch–word cross-modal interaction* |
| **6** | **MM-SHAP** | <img src="docs/examples/methods/06_MM-SHAP_visual.png" alt="MM-SHAP visual" width="210"> | <img src="docs/examples/methods/06_MM-SHAP_textual.png" alt="MM-SHAP textual" width="250"> | <img src="docs/examples/methods/06_MM-SHAP_multimodal.png" alt="MM-SHAP multimodal" width="250"><br/>*Modality shares (V-SHAP / T-SHAP)* |
| **7** | **RISE** | <img src="docs/examples/methods/07_RISE_visual.png" alt="RISE visual" width="210"><br/><img src="docs/examples/methods/07_RISE_fidelity_ablation.png" alt="RISE fidelity and ablation" width="210"><br/>*Saliency map & Deletion/Insertion fidelity* | —<br/>*(visual-only)* | —<br/>*(not applicable)* |
| **8** | **DIME** | <img src="docs/examples/methods/08_DIME_visual.png" alt="DIME visual" width="210"> | <img src="docs/examples/methods/08_DIME_textual.png" alt="DIME textual" width="250"> | <img src="docs/examples/methods/08_DIME_multimodal.png" alt="DIME multimodal" width="250"><br/>*Unimodal (UC) vs. Interaction (MI)* |

### Comparative Evaluation Summary (64 Instances)

| Method | Coverage | Precision | Recall | Native IoU | Top-10% IoU | Median Time / Instance |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | 7.5% | 9.2% | 5.4% | 0.031 | 0.043 | 45.4 min |
| **Anchors** | 1.3% | 20.1% | 1.3% | 0.010 | — | 8.4 min |
| **MMCE** | 42.2% | 11.8% | 41.3% | 0.067 | — | 0.9 min |
| **SHAP** | 12.7% | 11.8% | 13.0% | 0.044 | 0.048 | 8.4 min |
| **MultiSHAP** | 48.1% | 12.2% | 52.5% | 0.101 | 0.045 | 315.2 min |
| **MM-SHAP** | 12.2% | 12.7% | 14.0% | 0.049 | 0.071 | 15.1 min |
| **RISE** | 10.0% | 12.6% | 8.9% | 0.053 | 0.053 | 38.1 min |
| **DIME** | 19.0% | 10.1% | 14.8% | 0.057 | 0.043 | 388.0 min |

| Equal-Area Visual Coherence (Top-10% IoU) | Textual Ranking Agreement (Spearman $\bar{\rho}$) |
| :---: | :---: |
| ![Top-10% IoU boxplot](docs/examples/charts/topq10_iou_boxplot.png) | ![Textual ranking agreement](docs/examples/charts/textual_ranking_agreement.png) |
| **Multimodal Distributions per Method** | **Execution Time Distributions** |
| ![Multimodal distributions](docs/examples/charts/multimodal_distributions_per_method.png) | ![Execution times](docs/examples/charts/execution_times_boxplot.png) |

---

## Evaluation Methodology

### Visual Consistency with Ground Truth

RadiologyMC Ground Truth bounding boxes annotate **clinically relevant radiological regions** for the diagnostic question and do not necessarily reflect the model's internal decision process. Three distinct dimensions should therefore be kept separate:

* **Clinical relevance:** the anatomical or pathological area annotated by radiology experts (Ground Truth).
* **Spatial consistency:** the geometric overlap between the XAI explanation mask and the Ground Truth.
* **Model faithfulness:** the extent to which an explanation reflects MedGemma-4b-it's actual decision behavior, evaluated via perturbations, Deletion/Insertion curves, ablations, and counterfactual flips. Higher overlap with the Ground Truth is therefore not automatic evidence of higher faithfulness to the model.

Let $M$ be the set of pixels selected by the XAI method, $G$ the union of Ground Truth pixels, and $\Omega$ the set of all image pixels:

| Metric | Formula | Description |
| --- | :---: | --- |
| **Precision** | $\frac{\lvert M \cap G \rvert}{\lvert M \rvert}$ | Fraction of pixels selected by the method belonging to the Ground Truth |
| **Recall** | $\frac{\lvert M \cap G \rvert}{\lvert G \rvert}$ | Fraction of the Ground Truth covered by the explanation |
| **IoU** | $\frac{\lvert M \cap G \rvert}{\lvert M \cup G \rvert}$ | Ratio between the intersection and union of the selected and annotated regions |
| **Coverage** | $\frac{\lvert M \rvert}{\lvert \Omega \rvert}$ | Fraction of the total image area selected by the method |

Spatial metrics computed on native masks are strongly affected by the different mask sizes (`Coverage`) produced by each algorithm, since a larger mask naturally has a higher chance of intersecting the Ground Truth at random. To control for this effect, the six methods with continuous visual scores are also compared at **equal selected area (`top-10%` of pixels)** against the theoretical random baseline implemented in `src/analysis/metrics.py` as $\mathrm{IoU}_{\mathrm{random}} = \frac{c \cdot g}{c + g - c \cdot g}$, where $c = \frac{\lvert M \rvert}{\lvert \Omega \rvert}$ and $g = \frac{\lvert G \rvert}{\lvert \Omega \rvert}$.

### Statistical Comparisons and Multimodal Analysis

* **Method comparison (`top-10%`):** pairwise comparisons among the six continuous-score methods using the paired Wilcoxon signed-rank test, rank-biserial correlation as effect size, and sequential Holm correction for multiple testing.
* **Answer correctness:** comparison between correct and incorrect predictions via the two-sided Mann-Whitney $U$ test with Cliff's delta ($\delta$) on spatial metrics and Fisher's exact test on non-empty mask rates, with Holm correction; uncertainty is quantified with 95% Wilson (proportions) and 95% bootstrap (5,000 resamples) confidence intervals.
* **Cross-method spatial and textual agreement:** pairwise IoU (excess over random baseline) between visual masks of different methods, and per-instance Spearman's rank correlation ($\bar{\rho}$) on common question tokens ($\ge 5$ shared terms) to compare textual rankings across incompatible scales.
* **Multimodal analysis and timings:** multimodal quantities are evaluated on their native scales (MM-SHAP modality shares, LIME/SHAP ablation effects, MMCE visual vs. textual flip rates, RISE Deletion/Insertion curves and top-10% ablation, MultiSHAP/DIME interactions), alongside per-instance execution time distributions.

---

## Framework Architecture

The pipeline is split into two independent phases to decouple GPU-intensive explanation generation from CPU-based analysis and visualization:

* **Phase 1 (GPU / HPC):** loads dataset and MedGemma-4b-it, executes the selected XAI method(s), and serializes per-instance explanations (`.pkl`) and execution timings (`.csv`).
* **Phase 2 (CPU):** extracts and filters instances (`GT ≤ 50%`), computes spatial/statistical metrics, and generates comparative tables, charts, and single-instance qualitative figures directly from the saved `.pkl` files.

```mermaid
%%{init: {"flowchart": {"htmlLabels": true, "padding": 18, "nodeSpacing": 40}}}%%
flowchart TD
    subgraph Input["External Resources"]
        D[("RadiologyMC&nbsp;Dataset<br/>(GitHub)")]
        M["MedGemma&#8209;4b&#8209;it<br/>(Hugging&nbsp;Face)"]
    end

    subgraph Phase1["Phase 1: Explanation Generation (GPU / HPC)"]
        DL["Dataset&nbsp;Loader<br/>(dataset.py)"]
        MW["Model&nbsp;Inference<br/>(model.py)"]
        CLI1["01_run_xai.py"]
        subgraph XAI["XAI_Methods"]
            METHODS["•&nbsp;lime_xai.py<br/>•&nbsp;anchors_xai.py<br/>•&nbsp;mmce_xai.py<br/>•&nbsp;shap_xai.py<br/>•&nbsp;multishap_xai.py<br/>•&nbsp;mmshap_xai.py<br/>•&nbsp;rise_xai.py<br/>•&nbsp;dime_xai.py"]
        end
    end

    subgraph Storage["Intermediate Outputs"]
        PKL[/"Explanations&nbsp;(.pkl)<br/>Timings&nbsp;(.csv)"/]
    end

    subgraph Phase2["Phase 2: Analysis & Evaluation (CPU)"]
        CLI2["02_run_analysis.py"]
        EXT["Extraction&nbsp;&&nbsp;Filtering<br/>(extraction.py)"]
        CONF["Metrics&nbsp;&&nbsp;Comparison<br/>(comparison.py,&nbsp;metrics.py)"]
        VIS["Instance&nbsp;Visualization<br/>(visualize_instance.py)"]
    end

    subgraph Output["Final Results"]
        TAB[/"Comparative&nbsp;Tables<br/>(.csv)"/]
        CHART[/"Comparison&nbsp;Charts<br/>(.png,&nbsp;.pdf)"/]
        FIG[/"Qualitative&nbsp;Figures<br/>(.png,&nbsp;.pdf)"/]
    end

    D --> DL
    M --> MW
    DL --> CLI1
    MW --> CLI1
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
├── config.json                    # Centralized experimental parameters (model, analysis, 8 methods)
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── README.md                      # Documentation (Italian)
├── README.en.md                   # Documentation (English)
│
├── src/
│   ├── dataset.py                 # RadiologyMC loader and GT masks
│   ├── model.py                   # MedGemma-4b-it probabilistic VQA wrapper
│   │
│   ├── methods/                   # XAI method implementations
│   │   ├── lime_xai.py
│   │   ├── anchors_xai.py
│   │   ├── mmce_xai.py
│   │   ├── shap_xai.py
│   │   ├── multishap_xai.py
│   │   ├── mmshap_xai.py
│   │   ├── rise_xai.py
│   │   └── dime_xai.py
│   │
│   └── analysis/                  # Evaluation and visualization modules
│       ├── extraction.py          # Output extraction and filtering
│       ├── metrics.py             # Spatial metrics and statistical tests
│       ├── comparison.py          # Comparative analysis, tables, and charts
│       └── visualize_instance.py  # Single-instance qualitative figures
│
├── docs/
│   └── examples/
│       ├── methods/               # Per-method qualitative figures (Instance #3)
│       └── charts/                # Comparative evaluation charts (64 instances)
│
└── notebooks/
    ├── 01_LIME.ipynb ... 08_DIME.ipynb
    └── Analisi_e_confronto.ipynb
```

---

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone https://github.com/serafb/xai-radiology-vqa.git
cd xai-radiology-vqa

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Accept the gated model license on Hugging Face for [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) and configure an authorized token:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
# Windows PowerShell: $env:HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
```

---

## Usage

Both CLI scripts accept a centralized JSON configuration file (`--config config.json`) containing dataset, model, analysis, and per-method parameters. Any CLI flag passed explicitly overrides the corresponding value in `config.json`.

### 1. XAI Explanation Generation (GPU / HPC)

Run using `config.json` (or override a single method/instance, e.g. for SLURM array jobs):

```bash
python 01_run_xai.py --config config.json
python 01_run_xai.py --config config.json --method DIME --sample-index 3
```

Or run directly via CLI flags:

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

Run the full comparative evaluation using `config.json` (or explicit CLI flags):

```bash
python 02_run_analysis.py --config config.json
python 02_run_analysis.py \
    --pkl-dir ./output_pkl \
    --output-dir ./results \
    --example-instance 3
```

You can also regenerate per-instance qualitative figures only directly from saved `.pkl` files for a single instance, a list, a range, or all instances, even when only a single method has been run, using `--figures-only` or its alias `--single-instance`, and optionally filtering by `--method`:

```bash
python 02_run_analysis.py --config config.json --figures-only --instances 3,10,25
python 02_run_analysis.py --config config.json --figures-only --instances all --method DIME
```

Results are saved in `tables/` (`.csv`), `charts/` (`.png`, `.pdf`), and `single_method_figures/` (`.png`, `.pdf`).

### 3. Interactive Notebooks (Google Colab)

The `notebooks/` directory contains Colab-ready Jupyter notebooks, installing dependencies and mounting Google Drive in the opening cells, for **framework development, prototyping, and rapid testing**:

* `01_LIME.ipynb` – `08_DIME.ipynb`: standalone interactive examples for each XAI method on individual instances.
* `Analisi_e_confronto.ipynb`: interactive version of the quantitative analysis pipeline.

To run them on **Google Colab**, select a **GPU** runtime (*Runtime → Change runtime type → GPU*) and store your `HF_TOKEN` in Colab **Secrets**.

> **Note on Colab limits:** performance may be suboptimal with heavy parameter configurations, and Colab's session/VRAM limits may not be sufficient to process multiple instances or multiple methods in one run. On Colab, it is recommended to test **one method on one instance at a time** and adjust perturbation/sample parameters as needed. For full, reproducible batch runs, provided an adequate GPU environment or HPC cluster is available, use the CLI scripts `01_run_xai.py` and `02_run_analysis.py`.

---

## License

This project is distributed under the **MIT** License; see [LICENSE](LICENSE) for details.
