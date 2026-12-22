# Explainable AI for Radiological Visual Question Answering

> **English** | [Italiano](README.it.md)

### Implementation and Comparative Evaluation of XAI Methods for Vision-Language Models

> **Master's Thesis Project in Computer Engineering**\
> Università degli Studi di Napoli Federico II\
> Scuola Politecnica e delle Scienze di Base

A modular framework developed in **Python** for the application and comparative evaluation of **eight Explainable Artificial Intelligence (XAI) methods** on the **MedGemma-4b-it** Vision-Language model, in the context of radiological *Visual Question Answering* (VQA).

The project includes the generation of visual, textual, and multimodal explanations, the evaluation of their consistency with clinically relevant regions annotated in the **RadiologyMC** dataset, and the quantitative analysis of explanation properties, including their relationship with the correctness of the model's answers.

The architecture separates the explanation generation phase, which requires GPU resources, from the subsequent analysis and comparison phase, which can be executed on CPU.

---

## Project Objectives

The framework was developed to analyze and compare the behavior of different XAI approaches applied to a multimodal model in the radiological domain.

The experimental evaluation considers several complementary perspectives:

* **Spatial consistency with Ground Truth:** comparison between the regions highlighted by XAI methods and reference clinical annotations using Precision, Recall, Intersection over Union (IoU), and Coverage.
* **Answer correctness:** analysis of explanation properties by distinguishing between correct and incorrect predictions.
* **Comparison between visual explanations:** evaluation of the spatial overlap between regions identified by different methods.
* **Agreement between textual attributions:** comparison of importance rankings assigned to question terms.
* **Multimodal analysis:** study of the contributions of visual and textual components and their interactions.
* **Sensitivity to perturbations:** analysis of prediction variations following the modification or removal of specific input components.
* **Computational cost:** analysis of the execution times observed during explanation generation.

Since the considered methods produce explanations with different structures and meanings, the comparison is carried out on genuinely common and comparable properties, preserving the specific characteristics of each approach.

---

## Model and Dataset

### Vision-Language Model

The experiments use **MedGemma-4b-it**, a multimodal model from Google's MedGemma family specialized in processing medical content.

The model is employed in the radiological *Visual Question Answering* task, taking an image and a multiple-choice question as input.

The framework includes a dedicated wrapper (`src/modello.py`) for managing the model and computing the probabilities associated with the answer options. The model weights are not stored in this repository: they are downloaded automatically from Hugging Face Hub on first execution (cached locally via `--cache-dir` or `HF_HOME`) using an authorized `HF_TOKEN`.

**Hugging Face Model:** [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)

### RadiologyMC Dataset

The evaluation uses **RadiologyMC**, an experimental dataset built from radiological quizzes on *Radiology Masterclass*.

Instances include:

* Radiological images.
* Multiple-choice questions.
* Answer options and the correct answer.
* Spatial annotations of clinically relevant regions, used as Ground Truth (GT) for evaluating visual explanations.

Annotations of the regions of interest were created with the support of radiology experts.

The dataset includes questions belonging to the following macro-areas:

* Chest X-ray
* Abdominal X-ray
* CT Brain
* Trauma X-ray

The initial experimental sample comprises **78 annotated instances**, distributed across 11 quiz categories.

For comparative analyses of visual explanations, 14 instances characterized by bounding boxes covering more than 50% of the image area were excluded.

The final sample used for evaluation therefore comprises **64 instances**.

Images and annotations are hosted separately and are not bundled in this repository: `src/dataset.py` automatically downloads the annotation JSON and images on demand from the dataset repository (or reads a local JSON file when `--dataset-json` is specified).

**Dataset Repository:** [serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)

---

## Implemented XAI Methods

The framework integrates eight XAI methods characterized by different explanation principles, all connected to **MedGemma-4b-it** through a unified probabilistic VQA inference interface.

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

Since existing XAI libraries and reference implementations are not directly compatible with MedGemma-4b-it in a multiple-choice radiological VQA setting, all eight methods were connected to the model through custom probabilistic VQA adapters (`MedGemmaVQA`). The table below summarizes the implementation strategy and extensions introduced for each method (`✓` = yes, `✗` = no, `—` = not applicable):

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

Explanations are not necessarily directly comparable in terms of attribution magnitude. For this reason, the framework provides specific analysis procedures for the different types of outputs.

---

## Framework Architecture

The project is organized into two main phases to separate the computational workload:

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
        CLI2["02_run_analisi.py"]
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

### Phase 1 — XAI Explanation Generation (GPU / HPC)

The first phase includes:

1. Loading the dataset and annotations.
2. Initializing the MedGemma-4b-it model.
3. Executing the selected XAI method.
4. Generating explanations.
5. Saving experimental outputs.

Processing can be run on GPUs, including in HPC environments.

### Phase 2 — Analysis and Comparative Evaluation (CPU)

The second phase processes the outputs produced by the XAI methods to:

1. Extract and standardize experimental information.
2. Apply sample selection criteria.
3. Compute evaluation metrics.
4. Perform statistical comparisons.
5. Generate tables and visualizations.
6. Produce qualitative figures for individual instances.

This phase is designed to run on CPU, using the previously generated outputs.

---

## Repository Structure

```text
xai-radiology-vqa/
│
├── 01_run_xai.py                  # CLI for XAI explanation generation
├── 02_run_analisi.py              # CLI for quantitative analysis and visualization
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── README.md                      # Project documentation (English)
├── README.it.md                   # Project documentation (Italian)
│
├── src/
│   ├── dataset.py                 # Loading dataset, images, and GT annotations
│   ├── modello.py                 # MedGemma-4b-it wrapper
│   │
│   ├── metodi/                    # XAI method implementations
│   │   ├── lime_xai.py
│   │   ├── anchors_xai.py
│   │   ├── mmce_xai.py
│   │   ├── shap_xai.py
│   │   ├── multishap_xai.py
│   │   ├── mmshap_xai.py
│   │   ├── rise_xai.py
│   │   └── dime_xai.py
│   │
│   └── analisi/
│       ├── metriche.py            # Metrics and statistical tests
│       ├── estrazione.py          # Output extraction and normalization
│       ├── confronto.py           # Comparative analysis and result generation
│       └── visualizza_istanza.py  # Qualitative visualization of explanations
│
└── notebooks/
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

The main scripts allow automated execution of the two phases, while the notebooks allow interactive exploration of the implementations and outputs of individual methods.

---

## Installation

### Requirements

To use the framework, the following are required:

* Python and the dependencies specified in `requirements.txt`.
* Access to the MedGemma-4b-it model via Hugging Face.
* A compatible GPU environment for generating XAI explanations.
* A CPU environment for processing the generated results.

### Environment Setup

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd xai-radiology-vqa
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the spaCy language model used by the textual component of Anchors:

```bash
python -m spacy download en_core_web_md
```

### MedGemma Access

To use the model, you need a Hugging Face account authorized to access `google/medgemma-4b-it`.

After accepting the model's access terms, configure the Hugging Face token:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
```

The token must be kept confidential and must not be committed to version-controlled files in the repository.

---

## Usage

### 1. XAI Explanation Generation (GPU / HPC)

The `01_run_xai.py` script serves as the entry point for running the XAI methods.

It allows selecting a single method or running all implemented approaches.

#### Running a single method on a single instance

```bash
python 01_run_xai.py \
    --metodo DIME \
    --sample-index 3 \
    --output-dir ./output_pkl
```

This mode processes a specific dataset instance and is also suitable for distributed execution via independent jobs in HPC environments, such as through SLURM array jobs.

#### Running all methods on the entire dataset

```bash
python 01_run_xai.py \
    --metodo tutti \
    --start 0 \
    --end 77 \
    --output-dir ./output_pkl \
    --skip-existing
```

The `--skip-existing` option avoids regenerating outputs that are already available.

#### Output of the first phase

Results are saved in the directory specified by `--output-dir`.

The structure includes a subfolder for each method:

```text
output_pkl/
├── 01-LIME/
├── 02-Anchors/
├── 03-MMCE/
├── 04-SHAP/
├── 05-MultiSHAP/
├── 06-MMSHAP/
├── 07-RISE/
└── 08-DIME/
```

Outputs include serialized `.pkl` files containing the information produced by the methods for individual instances, as well as execution time data.

Dedicated notebooks for individual methods are also available in the `notebooks/` directory for interactive execution.

---

### 2. Quantitative Analysis and Result Generation (CPU)

Once the XAI outputs are generated, the analysis pipeline can be executed without repeating GPU computations.

The `02_run_analisi.py` script handles information extraction, metric calculation, statistical comparisons, and the generation of tables and figures.

#### Full execution

```bash
python 02_run_analisi.py \
    --cartella-pkl ./output_pkl \
    --output-dir ./risultati \
    --istanza-esempio 3
```

The `--istanza-esempio` parameter identifies the instance used to generate qualitative visualizations of the XAI methods. Results are saved in `tabelle/` (`.csv`), `grafici/` (`.png`, `.pdf`), and `figure_singoli_metodi/` (`.png`, `.pdf`).

#### Visualizing a single instance (even with a single method)

If only a subset of methods (or a single method) has been run on a specific instance, you can generate its qualitative figures directly without running the full comparative analysis:

```bash
python 02_run_analisi.py \
    --cartella-pkl ./output_pkl \
    --output-dir ./risultati \
    --istanza-esempio 3 \
    --solo-istanza
```

---

### 3. Interactive Notebooks

The `notebooks/` directory contains Jupyter notebooks originally created for **framework development, prototyping, and rapid testing**:

* `01_LIME.ipynb` – `08_DIME.ipynb`: standalone notebooks dedicated to each of the eight XAI methods, useful as interactive examples to inspect the implementation, test a single method on individual instances, and visualize intermediate outputs.
* `Analisi_e_confronto.ipynb`: interactive version of the quantitative evaluation and comparison pipeline.

For full, reproducible batch runs across the entire dataset (e.g., on GPU/HPC environments), the CLI scripts `01_run_xai.py` and `02_run_analisi.py` remain the recommended entry points.

---

## Evaluation Methodology

### Visual Consistency with Ground Truth

The spatial evaluation compares the regions highlighted by the XAI methods against the reference clinical annotations.

The main metrics include:

| Metric | Description |
| --- | --- |
| **Precision** | Fraction of pixels selected by the method belonging to the Ground Truth |
| **Recall** | Fraction of the Ground Truth covered by the explanation |
| **IoU** | Ratio between the intersection and union of the selected and annotated regions |
| **Coverage** | Fraction of the total image area selected by the method |

Because the native masks of the methods cover different areas, the direct comparison among methods with a continuous visual score is also performed at **equal selected area (`top-10%` of pixels)** and compared against the theoretical random baseline ($\mathrm{IoU}_{\mathrm{random}}$).

### Statistical Comparisons and Multimodal Analysis

* **Comparison between methods (`top-10%`):** paired Wilcoxon signed-rank test with rank-biserial correlation and sequential Holm correction.
* **Analysis by answer correctness:** comparison between correct and incorrect predictions using the Mann–Whitney U test (Cliff's $\delta$), Fisher's exact test for proportions, and Holm correction.
* **Agreement between textual attributions:** per-instance normalization and Spearman's rank correlation ($\bar{\rho}$) on common tokens.
* **Multimodal analysis and timing:** aggregation of native quantities (MM-SHAP shares, LIME/SHAP ablations, MMCE counterfactuals, RISE ablation, MultiSHAP/DIME interactions) and distribution of execution times per instance.

---

## License

This project is distributed under the **MIT** License — see the [LICENSE](LICENSE) file for details.
