# Explainable AI per il Visual Question Answering Radiologico

> **Italiano** | [English](README.en.md)

**Implementazione e valutazione comparativa di metodi XAI per modelli Vision-Language**

> **Progetto di Tesi di Laurea Magistrale in Ingegneria Informatica**\
> Università degli Studi di Napoli Federico II, Scuola Politecnica e delle Scienze di Base

Framework modulare sviluppato in **Python** per l'applicazione e la valutazione comparativa di **otto metodi di Explainable Artificial Intelligence (XAI)**, tra cui **MMCE**, un metodo controfattuale multimodale originale sviluppato da zero, sul modello Vision-Language **MedGemma-4b-it**, nell'ambito del *Visual Question Answering* (VQA) radiologico.

L'architettura separa la generazione delle spiegazioni su GPU/HPC dalla valutazione quantitativa, dal confronto statistico e dalla visualizzazione qualitativa su CPU rispetto alle annotazioni cliniche di **RadiologyMC**.

---

## Indice

* [Principali contributi](#principali-contributi)
* [Modello e dataset](#modello-e-dataset)
* [Metodi XAI implementati](#metodi-xai-implementati)
* [Esempi di output](#esempi-di-output)
* [Metodologia di valutazione](#metodologia-di-valutazione)
* [Architettura del framework](#architettura-del-framework)
* [Struttura del repository](#struttura-del-repository)
* [Installazione](#installazione)
* [Utilizzo](#utilizzo)
* [Licenza](#licenza)

---

## Principali contributi

* **Costruzione e annotazione del dataset RadiologyMC:** raccolta, strutturazione e annotazione delle bounding box cliniche di Ground Truth tramite Label Studio a partire da quiz di *Radiology Masterclass* ([serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)).
* **Framework modulare per otto metodi XAI su VQA radiologico:** interfaccia unificata (`src/model.py`, `src/methods/`) che applica otto approcci di spiegabilità a MedGemma-4b-it attraverso lo stesso wrapper probabilistico su quesiti a risposta multipla.
* **Integrazione, adattamento e reimplementazione:** integrazione ed estensione multimodale di librerie esistenti (**LIME**, **Anchors**, **SHAP**), integrazione con adattamento VQA (**MM-SHAP**) e reimplementazione autonoma di algoritmi proposti in letteratura (**MultiSHAP**, **RISE**, **DIME**).
* **Sviluppo originale di MMCE:** progettazione e implementazione da zero di *Minimal Multimodal Counterfactual Explanations* (`src/methods/mmce_xai.py`), metodo controfattuale multimodale basato su perturbazione greedy progressiva di superpixel e parole della domanda.
* **Metodologia di valutazione comparativa:** protocollo quantitativo su CPU (`src/analysis/`) che combina metriche spaziali rispetto alla Ground Truth (native e a parità di area `top-10%`), test statistici non parametrici (Wilcoxon, Mann-Whitney U, Fisher con correzione di Holm), accordo cross-metodo visivo/testuale e analisi multimodale.
* **Architettura disaccoppiata GPU/HPC e CPU:** separazione netta tra generazione delle spiegazioni con serializzazione su disco (`01_run_xai.py`, `.pkl` e `.csv`) e analisi/visualizzazione riproducibile su CPU (`02_run_analysis.py`).
* **Riproducibilità configurabile:** gestione centralizzata dei parametri sperimentali tramite `config.json` (con override da riga di comando) e notebook interattivi per prototipazione su Google Colab (`notebooks/`).

---

## Modello e dataset

### Modello Vision-Language

Gli esperimenti utilizzano **MedGemma-4b-it** ([google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)), modello Vision-Language medico della famiglia MedGemma di Google, interrogato su quesiti VQA radiologici a risposta multipla tramite un wrapper probabilistico dedicato (`src/model.py`). I pesi del modello non sono inclusi nel repository e vengono scaricati automaticamente da Hugging Face Hub alla prima esecuzione (con cache locale via `--cache-dir` o `HF_HOME`) mediante un `HF_TOKEN` autorizzato.

### Dataset RadiologyMC

La valutazione utilizza **RadiologyMC** ([serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)), costruito a partire da quiz di *Radiology Masterclass* su quattro macro-aree (*Chest X-ray*, *Abdominal X-ray*, *CT Brain*, *Trauma X-ray*) con bounding box di Ground Truth (GT) annotate con il supporto di esperti di radiologia:

* **Campione iniziale:** 78 istanze annotate distribuite in 11 categorie di quiz.
* **Campione analizzato:** 64 istanze (escluse 14 istanze la cui unione delle bounding box GT supera il 50% dell'area dell'immagine).

Immagini e annotazioni sono ospitate separatamente e scaricate automaticamente al volo da `src/dataset.py` (oppure caricate da un JSON locale tramite `--dataset-json`).

---

## Metodi XAI implementati

Tutti gli otto metodi sono integrati con **MedGemma-4b-it** attraverso la stessa interfaccia probabilistica VQA:

| \# | Metodo | Approccio | Riferimento | Implementazione | Output principali |
| --- | --- | --- | --- | --- | --- |
| 1 | **LIME** | Spiegazione locale perturbativa | [marcotcr/lime](https://github.com/marcotcr/lime) | Integrazione ed estensione | Superpixel SLIC, attribuzioni testuali e ablazione multimodale |
| 2 | **Anchors** | Regole locali sufficienti | [SeldonIO/alibi](https://github.com/SeldonIO/alibi) | Integrazione ed estensione | Ancore visuali, regole testuali e analisi di stabilità alla rimozione |
| 3 | **MMCE\*** | Spiegazione controfattuale | [Wachter et al. (2017)](https://arxiv.org/abs/1711.00399) | **Sviluppo originale** | Perturbazione greedy di superpixel e parole, analisi del flip della predizione |
| 4 | **SHAP** | Attribuzione basata sui valori di Shapley | [shap/shap](https://github.com/shap/shap) | Integrazione ed estensione | Attribuzioni visuali e testuali, ablazione multimodale |
| 5 | **MultiSHAP** | Analisi delle interazioni cross-modali | [WGLab/MultiSHAP](https://github.com/WGLab/MultiSHAP) | Reimplementazione | Matrice di interazione patch–parola ($I_{\mathrm{CCS}}$) via campionamento Monte Carlo |
| 6 | **MM-SHAP** | Attribuzione multimodale | [jornjan/mmshap-XAI2024](https://github.com/jornjan/mmshap-XAI2024) | Integrazione | Attribuzioni visuali e testuali, importanza relativa delle modalità ($V\text{-SHAP}$ / $T\text{-SHAP}$) |
| 7 | **RISE** | Salienza visuale perturbativa | [eclique/RISE](https://github.com/eclique/RISE) | Reimplementazione | Mappa di salienza, curve Deletion/Insertion (AUC) e ablazione top-10% |
| 8 | **DIME** | Decomposizione multimodale | [lvyiwei1/DIME](https://github.com/lvyiwei1/DIME) | Reimplementazione | Contributi unimodali (UC) e interazioni multimodali (MI) |

> **\*MMCE (*Minimal Multimodal Counterfactual Explanations*)** è un metodo controfattuale multimodale originale progettato e implementato da zero in questo lavoro. Pur ispirandosi al principio generale di minimalità delle spiegazioni controfattuali introdotto in letteratura da Wachter et al. (2017), introduce una specifica procedura algoritmica greedy per il VQA che perturba progressivamente superpixel SLIC dell'immagine e token della domanda fino a indurre il cambio di predizione del modello.

### Adattamenti ed estensioni multimodali

Riepilogo degli interventi di adattamento VQA e delle estensioni introdotte per ciascun metodo (`✓` = sì, `✗` = no, `—` = non applicabile):

| Metodo | Libreria integrata | Sviluppo | Adattamento VQA | Componente visuale | Componente testuale | Valutazione multimodale nativa | Estensione multimodale |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **Anchors** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MMCE\*** | ✗ | **Originale** | ✓ | ✓ | ✓ | ✓ | ✗ |
| **SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MultiSHAP** | ✗ | Reimplementazione | ✓ | ✓ | ✓ | ✓ | ✗ |
| **MM-SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✗ |
| **RISE** | ✗ | Reimplementazione | ✓ | ✓ | ✗ | ✗ | — |
| **DIME** | ✗ | Reimplementazione | ✓ | ✓ | ✓ | ✓ | ✗ |

Le estensioni multimodali comprendono l'analisi di ablazione individuale e congiunta delle evidenze visuali e testuali per **LIME** e **SHAP** e il test di stabilità alla rimozione delle ancore per **Anchors**; per **RISE** sono inoltre incluse le curve di fedeltà Deletion/Insertion e l'ablazione del top-10% dei pixel.

---

## Esempi di output

Di seguito sono riportati alcuni esempi di risultati generati direttamente da `02_run_analysis.py` sul benchmark **RadiologyMC** (`N = 64` istanze analizzate).

### Esempio qualitativo su singola istanza: Istanza #3 (*Abdominal X-ray*)

**Input (Quesito e immagine originale)**

| Campo | Contenuto |
| --- | --- |
| **Immagine di input** | <img src="docs/examples/methods/00_input_clean.png" alt="Istanza 3: radiografia addominale originale senza bounding box" width="170"> |
| **Domanda** | *"Patient with abdominal pain, vomiting, and constipation. What is the radiological diagnosis?"* |
| **Opzioni** | A. Caecal volvulus, B. Sigmoid volvulus, C. Small bowel obstruction, D. Perforation, E. Normal |

**Ground Truth, spiegazione clinica e predizione del modello**

| Campo | Contenuto |
| --- | --- |
| **Ground Truth** | **Caecal volvulus** |
| **Bounding Box Ground Truth** | <img src="docs/examples/methods/00_gt_boxes.png" alt="Istanza 3: radiografia addominale con bounding box di Ground Truth in verde" width="170"> |
| **Spiegazione (RadiologyMC)** | *"The large bowel is massively dilated, the caecal pole is displaced and the right iliac fossa (RIF) is devoid of bowel gas. These are typical appearances of caecal volvulus."* |
| **Predizione MedGemma-4b-it** | **Small bowel obstruction** (`85,2%`), seguita da *Sigmoid volvulus* (`14,8%`) |

<p align="center">
  <img src="docs/examples/methods/00_pred_probs.png" alt="Distribuzione di probabilità predetta da MedGemma-4b-it sull'Istanza 3" width="65%">
  <br/>
  <em>Distribuzione di probabilità predetta da MedGemma-4b-it sulle cinque opzioni di risposta.</em>
</p>

#### Output per singolo metodo (1–8: componente visuale, testuale e analisi multimodale)

I metodi sono presentati nell'ordine `1`–`8`, mostrando per ciascuno la spiegazione visuale (riquadro verde = Ground Truth clinica), le attribuzioni testuali (ove presenti) e l'output multimodale nativo o l'estensione multimodale/di fedeltà introdotta nel framework:

| # | Metodo | Visuale | Testuale | Multimodale |
| :-: | --- | :---: | :---: | :---: |
| **1** | **LIME** | <img src="docs/examples/methods/01_LIME_visual.png" alt="LIME visivo" width="210"> | <img src="docs/examples/methods/01_LIME_textual.png" alt="LIME testuale" width="250"> | <img src="docs/examples/methods/01_LIME_multimodal.png" alt="LIME ablazione multimodale" width="250"><br/>*Estensione di ablazione visiva/testuale* |
| **2** | **Anchors** | <img src="docs/examples/methods/02_Anchors_visual.png" alt="Anchors visivo" width="210"> | <img src="docs/examples/methods/02_Anchors_textual.png" alt="Anchors regola testuale" width="250"> | <img src="docs/examples/methods/02_Anchors_multimodal.png" alt="Anchors confidenza visiva vs testuale" width="250"><br/>*Confronto confidenza ancore visiva vs. testuale* |
| **3** | **MMCE** | <img src="docs/examples/methods/03_MMCE_visual.png" alt="MMCE visivo" width="210"> | <img src="docs/examples/methods/03_MMCE_textual.png" alt="MMCE testuale" width="250"> | <img src="docs/examples/methods/03_MMCE_multimodal.png" alt="MMCE multimodale" width="250"><br/>*Confronto flip controfattuale visivo vs. testuale* |
| **4** | **SHAP** | <img src="docs/examples/methods/04_SHAP_visual.png" alt="SHAP visivo" width="210"> | <img src="docs/examples/methods/04_SHAP_textual.png" alt="SHAP testuale" width="250"> | <img src="docs/examples/methods/04_SHAP_multimodal.png" alt="SHAP ablazione multimodale" width="250"><br/>*Estensione di ablazione visiva/testuale* |
| **5** | **MultiSHAP** | <img src="docs/examples/methods/05_MultiSHAP_visual.png" alt="MultiSHAP visivo" width="210"> | <img src="docs/examples/methods/05_MultiSHAP_textual.png" alt="MultiSHAP testuale" width="250"> | <img src="docs/examples/methods/05_MultiSHAP_multimodal.png" alt="MultiSHAP multimodale" width="250"><br/>*Interazioni cross-modali patch–parola* |
| **6** | **MM-SHAP** | <img src="docs/examples/methods/06_MM-SHAP_visual.png" alt="MM-SHAP visivo" width="210"> | <img src="docs/examples/methods/06_MM-SHAP_textual.png" alt="MM-SHAP testuale" width="250"> | <img src="docs/examples/methods/06_MM-SHAP_multimodal.png" alt="MM-SHAP multimodale" width="250"><br/>*Quote delle modalità (V-SHAP / T-SHAP)* |
| **7** | **RISE** | <img src="docs/examples/methods/07_RISE_visual.png" alt="RISE visivo" width="210"><br/><img src="docs/examples/methods/07_RISE_fidelity_ablation.png" alt="RISE fedeltà e ablazione" width="210"><br/>*Mappa di salienza e curve Deletion/Insertion* | —<br/>*(solo visuale)* | —<br/>*(non applicabile)* |
| **8** | **DIME** | <img src="docs/examples/methods/08_DIME_visual.png" alt="DIME visivo" width="210"> | <img src="docs/examples/methods/08_DIME_textual.png" alt="DIME testuale" width="250"> | <img src="docs/examples/methods/08_DIME_multimodal.png" alt="DIME multimodale" width="250"><br/>*Contributo unimodale (UC) vs. interazione (MI)* |

### Riepilogo della valutazione comparativa (64 istanze)

| Metodo | Coverage | Precision | Recall | IoU nativa | IoU top-10% | Tempo mediano / istanza |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | 7,5% | 9,2% | 5,4% | 0,031 | 0,043 | 45,4 min |
| **Anchors** | 1,3% | 20,1% | 1,3% | 0,010 | — | 8,4 min |
| **MMCE** | 42,2% | 11,8% | 41,3% | 0,067 | — | 0,9 min |
| **SHAP** | 12,7% | 11,8% | 13,0% | 0,044 | 0,048 | 8,4 min |
| **MultiSHAP** | 48,1% | 12,2% | 52,5% | 0,101 | 0,045 | 315,2 min |
| **MM-SHAP** | 12,2% | 12,7% | 14,0% | 0,049 | 0,071 | 15,1 min |
| **RISE** | 10,0% | 12,6% | 8,9% | 0,053 | 0,053 | 38,1 min |
| **DIME** | 19,0% | 10,1% | 14,8% | 0,057 | 0,043 | 388,0 min |

| Coerenza visuale a parità di area (Top-10% IoU) | Accordo dei ranking testuali (Spearman $\bar{\rho}$) |
| :---: | :---: |
| ![Top-10% IoU boxplot](docs/examples/charts/topq10_iou_boxplot.png) | ![Accordo testuale](docs/examples/charts/textual_ranking_agreement.png) |
| **Distribuzioni multimodali per metodo** | **Distribuzione dei tempi di esecuzione** |
| ![Distribuzioni multimodali](docs/examples/charts/multimodal_distributions_per_method.png) | ![Tempi di esecuzione](docs/examples/charts/execution_times_boxplot.png) |

---

## Metodologia di valutazione

### Coerenza visuale con la Ground Truth

Le bounding box della Ground Truth di RadiologyMC identificano **regioni radiologiche clinicamente rilevanti** per il quesito diagnostico, e non rappresentano necessariamente il processo decisionale interno del modello. Occorre pertanto distinguere tre dimensioni concettualmente diverse:

* **Rilevanza clinica:** l'area anatomica o patologica annotata dagli esperti di radiologia (Ground Truth).
* **Coerenza spaziale:** la sovrapposizione geometrica tra la maschera prodotta dal metodo XAI e la Ground Truth.
* **Fedeltà al modello:** la capacità della spiegazione di riflettere l'effettivo comportamento decisionale di MedGemma-4b-it, valutata tramite perturbazioni, curve Deletion/Insertion, ablazioni e flip controfattuali. Una maggiore sovrapposizione con la Ground Truth non costituisce quindi prova automatica di maggiore fedeltà al modello.

Indicando con $M$ l'insieme dei pixel selezionati dal metodo XAI, con $G$ l'unione dei pixel della Ground Truth e con $\Omega$ l'insieme dei pixel dell'immagine:

| Metrica | Formula | Descrizione |
| --- | :---: | --- |
| **Precision** | $\frac{\lvert M \cap G \rvert}{\lvert M \rvert}$ | Frazione dei pixel selezionati dal metodo appartenenti alla Ground Truth |
| **Recall** | $\frac{\lvert M \cap G \rvert}{\lvert G \rvert}$ | Frazione della Ground Truth coperta dalla spiegazione |
| **IoU** | $\frac{\lvert M \cap G \rvert}{\lvert M \cup G \rvert}$ | Rapporto tra l'intersezione e l'unione delle regioni selezionate e annotate |
| **Coverage** | $\frac{\lvert M \rvert}{\lvert \Omega \rvert}$ | Frazione della superficie complessiva dell'immagine selezionata dal metodo |

Le metriche spaziali calcolate sulle maschere native risentono fortemente delle diverse estensioni (`Coverage`) prodotte da ciascun algoritmo: una maschera più ampia ha infatti una probabilità maggiore di intersecare la Ground Truth anche per puro caso. Per attenuare questo effetto, i sei metodi dotati di score visuale continuo sono confrontati anche **a parità di area selezionata (`top-10%` dei pixel)** rispetto al riferimento teorico casuale definito in `src/analysis/metrics.py` come $\mathrm{IoU}_{\mathrm{caso}} = \frac{c \cdot g}{c + g - c \cdot g}$, dove $c = \frac{\lvert M \rvert}{\lvert \Omega \rvert}$ e $g = \frac{\lvert G \rvert}{\lvert \Omega \rvert}$.

### Confronti statistici e analisi multimodale

* **Confronto tra metodi (`top-10%`):** confronti appaiati tra i sei metodi a score continuo mediante test dei ranghi con segno di Wilcoxon, correlazione rango-biseriale come misura della dimensione dell'effetto e correzione sequenziale di Holm per confronti multipli.
* **Correttezza della risposta:** confronto tra predizioni corrette ed errate mediante test $U$ di Mann-Whitney a due code con delta di Cliff ($\delta$) sulle metriche spaziali e test esatto di Fisher sulla disponibilità di maschere non vuote, con correzione di Holm; l'incertezza è stimata con intervalli di confidenza al 95% di Wilson (proporzioni) e bootstrap (5.000 ricampionamenti).
* **Accordo spaziale e testuale tra metodi:** IoU a coppie tra le maschere visuali di metodi diversi (al netto del riferimento casuale) e correlazione di rango di Spearman ($\bar{\rho}$) per istanza sui token comuni della domanda ($\ge 5$ parole condivise), così da confrontare gli ordinamenti senza mescolare scale diverse.
* **Analisi multimodale e tempi:** le grandezze multimodali sono analizzate nelle rispettive scale native (quote MM-SHAP, effetti di ablazione LIME/SHAP, tassi di flip visuale vs. testuale MMCE, curve Deletion/Insertion e ablazione top-10% RISE, interazioni MultiSHAP/DIME), insieme alle distribuzioni dei tempi di esecuzione per istanza.

---

## Architettura del framework

La pipeline è suddivisa in due fasi indipendenti per separare la generazione delle spiegazioni su GPU dall'analisi quantitativa e visualizzazione su CPU:

* **Fase 1 (GPU / HPC):** carica il dataset e MedGemma-4b-it, esegue i metodi XAI selezionati e serializza le spiegazioni (`.pkl`) e i tempi di esecuzione (`.csv`).
* **Fase 2 (CPU):** estrae e filtra le istanze (`GT ≤ 50%`), calcola metriche spaziali e test statistici e genera tabelle, grafici comparativi e figure qualitative direttamente dai `.pkl`.

```mermaid
%%{init: {"flowchart": {"htmlLabels": true, "padding": 18, "nodeSpacing": 40}}}%%
flowchart TD
    subgraph Input["Risorse Esterne"]
        D[("Dataset&nbsp;RadiologyMC<br/>(GitHub)")]
        M["MedGemma&#8209;4b&#8209;it<br/>(Hugging&nbsp;Face)"]
    end

    subgraph Fase1["Fase 1: Generazione Spiegazioni (GPU / HPC)"]
        DL["Dataset&nbsp;Loader<br/>(dataset.py)"]
        MW["Inferenza&nbsp;Modello<br/>(model.py)"]
        CLI1["01_run_xai.py"]
        subgraph XAI["XAI_Methods"]
            METHODS["•&nbsp;lime_xai.py<br/>•&nbsp;anchors_xai.py<br/>•&nbsp;mmce_xai.py<br/>•&nbsp;shap_xai.py<br/>•&nbsp;multishap_xai.py<br/>•&nbsp;mmshap_xai.py<br/>•&nbsp;rise_xai.py<br/>•&nbsp;dime_xai.py"]
        end
    end

    subgraph Storage["Output Intermedi"]
        PKL[/"Spiegazioni&nbsp;(.pkl)<br/>Tempi&nbsp;(.csv)"/]
    end

    subgraph Fase2["Fase 2: Analisi e Valutazione (CPU)"]
        CLI2["02_run_analysis.py"]
        EXT["Estrazione&nbsp;e&nbsp;Filtro<br/>(extraction.py)"]
        CONF["Metriche&nbsp;e&nbsp;Confronto<br/>(comparison.py,&nbsp;metrics.py)"]
        VIS["Visualizzazione&nbsp;Istanza<br/>(visualize_instance.py)"]
    end

    subgraph Output["Risultati Finali"]
        TAB[/"Tabelle&nbsp;Comparative<br/>(.csv)"/]
        CHART[/"Grafici&nbsp;di&nbsp;Confronto<br/>(.png,&nbsp;.pdf)"/]
        FIG[/"Figure&nbsp;Qualitative<br/>(.png,&nbsp;.pdf)"/]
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

## Struttura del repository

```text
xai-radiology-vqa/
│
├── 01_run_xai.py                  # CLI per la generazione delle spiegazioni XAI (GPU / HPC)
├── 02_run_analysis.py             # CLI per analisi quantitativa e visualizzazione (CPU)
├── config.json                    # Parametri sperimentali centralizzati (modello, analisi, 8 metodi)
├── requirements.txt               # Dipendenze Python
├── LICENSE                        # Licenza MIT
├── README.md                      # Documentazione (Italiano)
├── README.en.md                   # Documentazione (Inglese)
│
├── src/
│   ├── dataset.py                 # Caricamento RadiologyMC e maschere GT
│   ├── model.py                   # Wrapper probabilistico VQA per MedGemma-4b-it
│   │
│   ├── methods/                   # Implementazioni degli 8 metodi XAI
│   │   ├── lime_xai.py
│   │   ├── anchors_xai.py
│   │   ├── mmce_xai.py
│   │   ├── shap_xai.py
│   │   ├── multishap_xai.py
│   │   ├── mmshap_xai.py
│   │   ├── rise_xai.py
│   │   └── dime_xai.py
│   │
│   └── analysis/                  # Moduli di valutazione e visualizzazione
│       ├── extraction.py          # Estrazione e filtro degli output
│       ├── metrics.py             # Metriche spaziali e test statistici
│       ├── comparison.py          # Analisi comparativa, tabelle e grafici
│       └── visualize_instance.py  # Figure qualitative su singola istanza
│
├── docs/
│   └── examples/
│       ├── methods/               # Figure qualitative per singolo metodo (Istanza #3)
│       └── charts/                # Grafici comparativi sulle 64 istanze analizzate
│
└── notebooks/
    ├── 01_LIME.ipynb ... 08_DIME.ipynb
    └── Analisi_e_confronto.ipynb
```

---

## Installazione

Richiede **Python ≥ 3.10**.

```bash
git clone https://github.com/serafb/xai-radiology-vqa.git
cd xai-radiology-vqa

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Accettare la licenza del modello *gated* [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) su Hugging Face e configurare un token autorizzato:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
# Windows PowerShell: $env:HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
```

---

## Utilizzo

Entrambi gli script CLI supportano un file di configurazione JSON centralizzato (`--config config.json`) con i parametri di dataset, modello, analisi e di ciascun metodo XAI. Eventuali flag passati da riga di comando sovrascrivono i valori di `config.json`.

### 1. Generazione delle spiegazioni XAI (GPU / HPC)

Esecuzione tramite `config.json` (con eventuale override su singolo metodo/istanza, adatto a SLURM array job):

```bash
python 01_run_xai.py --config config.json
python 01_run_xai.py --config config.json --method DIME --sample-index 3
```

Oppure direttamente da riga di comando:

```bash
python 01_run_xai.py \
    --method all \
    --start 0 \
    --end 77 \
    --output-dir ./output_pkl \
    --skip-existing
```

Gli output vengono salvati in sottocartelle dedicate (`01-LIME/` … `08-DIME/`) come file `.pkl` e `*_execution_times.csv`.

### 2. Analisi quantitativa e visualizzazione (CPU)

Esecuzione completa tramite `config.json` (oppure con flag espliciti):

```bash
python 02_run_analysis.py --config config.json
python 02_run_analysis.py \
    --pkl-dir ./output_pkl \
    --output-dir ./results \
    --example-instance 3
```

È inoltre possibile rigenerare le sole figure qualitative direttamente dai file `.pkl` per una singola istanza, un elenco, un intervallo o tutte le istanze, anche quando è stato eseguito un solo metodo, usando `--figures-only` o il suo alias `--single-instance` e filtrando opzionalmente con `--method`:

```bash
python 02_run_analysis.py --config config.json --figures-only --instances 3,10,25
python 02_run_analysis.py --config config.json --figures-only --instances all --method DIME
```

I risultati vengono salvati in `tables/` (`.csv`), `charts/` (`.png`, `.pdf`) e `single_method_figures/` (`.png`, `.pdf`).

### 3. Notebook interattivi (Google Colab)

La directory `notebooks/` raccoglie notebook Jupyter pronti per **Google Colab**, con installazione delle dipendenze e montaggio di Google Drive nelle prime celle, pensati per **sviluppo del framework, prototipazione e test rapido**:

* `01_LIME.ipynb` – `08_DIME.ipynb`: esempi interattivi dedicati a ciascun metodo XAI su singole istanze.
* `Analisi_e_confronto.ipynb`: versione interattiva della pipeline di valutazione quantitativa.

Per eseguirli su **Google Colab**, selezionare un runtime **GPU** (*Runtime → Cambia tipo di runtime → GPU*) e salvare `HF_TOKEN` nei **Secrets** di Colab.

> **Nota sui limiti di Colab:** con configurazioni di parametri pesanti le prestazioni potrebbero non essere ottimali e i limiti di sessione/VRAM potrebbero non essere sufficienti per elaborare più istanze o più metodi in un'unica esecuzione. Su Colab è consigliato eseguire **un solo metodo su una singola istanza alla volta** e calibrare opportunamente i parametri (es. numero di perturbazioni/campioni). Per esecuzioni complete e riproducibili, disponendo di un ambiente con risorse hardware adeguate (es. workstation GPU dedicata o cluster HPC), restano consigliati gli script CLI `01_run_xai.py` e `02_run_analysis.py`.

---

## Licenza

Questo progetto è distribuito con licenza **MIT**; vedi [LICENSE](LICENSE) per i dettagli.
