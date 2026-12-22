# Explainable AI per il Visual Question Answering Radiologico

> [English](README.md) | **Italiano**

### Implementazione e valutazione comparativa di metodi XAI per modelli Vision-Language

> **Progetto di Tesi di Laurea Magistrale in Ingegneria Informatica**\
> Università degli Studi di Napoli Federico II\
> Scuola Politecnica e delle Scienze di Base

Framework modulare sviluppato in **Python** per l'applicazione e la valutazione comparativa di **otto metodi di Explainable Artificial Intelligence (XAI)** sul modello Vision-Language **MedGemma-4b-it**, nell'ambito del *Visual Question Answering* (VQA) radiologico.

Il progetto comprende la generazione di spiegazioni visuali, testuali e multimodali, la valutazione della loro coerenza con le regioni clinicamente rilevanti annotate nel dataset **RadiologyMC** e l'analisi quantitativa delle proprietà delle spiegazioni, anche in relazione alla correttezza delle risposte del modello.

L'architettura separa la fase di generazione delle spiegazioni, che richiede risorse GPU, dalla successiva fase di analisi e confronto, eseguibile su CPU.

---

## Obiettivi del progetto

Il framework è stato sviluppato per analizzare e confrontare il comportamento di differenti approcci XAI applicati a un modello multimodale in ambito radiologico.

La valutazione sperimentale considera diverse prospettive complementari:

* **Coerenza spaziale con la Ground Truth:** confronto tra le regioni evidenziate dai metodi XAI e le annotazioni cliniche di riferimento mediante Precision, Recall, Intersection over Union (IoU) e Coverage.
* **Correttezza della risposta:** analisi delle proprietà delle spiegazioni distinguendo le predizioni corrette da quelle errate.
* **Confronto tra spiegazioni visuali:** valutazione della sovrapposizione spaziale tra le regioni individuate da metodi differenti.
* **Accordo tra attribuzioni testuali:** confronto degli ordinamenti di importanza attribuiti ai termini delle domande.
* **Analisi multimodale:** studio dei contributi delle componenti visuale e testuale e delle relative interazioni.
* **Sensibilità alle perturbazioni:** analisi delle variazioni delle predizioni in seguito alla modifica o rimozione di specifiche componenti dell'input.
* **Costo computazionale:** analisi dei tempi osservati durante la generazione delle spiegazioni.

Poiché i metodi considerati producono spiegazioni con strutture e significati differenti, il confronto viene effettuato sulle proprietà effettivamente comuni e confrontabili, preservando le caratteristiche specifiche di ciascun approccio.

---

## Modello e dataset

### Modello Vision-Language

Gli esperimenti utilizzano **MedGemma-4b-it**, un modello multimodale della famiglia MedGemma sviluppata da Google e specializzata nell'elaborazione di contenuti medici.

Il modello viene impiegato nel task di *Visual Question Answering* radiologico, ricevendo in input un'immagine e una domanda a risposta multipla.

Il framework comprende un wrapper dedicato (`src/modello.py`) alla gestione del modello e al calcolo delle probabilità associate alle opzioni di risposta. I pesi del modello non sono inclusi in questo repository: vengono scaricati automaticamente da Hugging Face Hub alla prima esecuzione (con cache locale configurabile tramite `--cache-dir` o `HF_HOME`) mediante un `HF_TOKEN` autorizzato.

**Modello Hugging Face:** [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)

### Dataset RadiologyMC

La valutazione utilizza **RadiologyMC**, un dataset sperimentale costruito a partire da quesiti radiologici di *Radiology Masterclass*.

Le istanze comprendono:

* Immagini radiologiche.
* Domande a risposta multipla.
* Opzioni di risposta e risposta corretta.
* Annotazioni spaziali delle regioni clinicamente rilevanti, utilizzate come Ground Truth (GT) per la valutazione delle spiegazioni visuali.

Le annotazioni delle regioni di interesse sono state realizzate con il supporto di esperti di radiologia.

Il dataset comprende quesiti appartenenti alle macro-aree:

* Chest X-ray
* Abdominal X-ray
* CT Brain
* Trauma X-ray

Il campione sperimentale iniziale comprende **78 istanze annotate**, distribuite tra 11 categorie di quiz.

Per le analisi comparative delle spiegazioni visuali sono state escluse 14 istanze caratterizzate da bounding box con un'area superiore al 50% della superficie dell'immagine.

Il campione finale utilizzato per la valutazione comprende pertanto **64 istanze**.

Immagini e annotazioni sono ospitate separatamente e non sono incluse in questo repository: `src/dataset.py` scarica automaticamente il JSON delle annotazioni e le immagini al volo dal repository dedicato (oppure legge un file JSON locale se viene passato `--dataset-json`).

**Repository dataset:** [serafb/RadiologyMC-dataset](https://github.com/serafb/RadiologyMC-dataset)

---

## Metodi XAI implementati

Il framework integra otto metodi XAI caratterizzati da differenti principi di spiegazione, tutti collegati a **MedGemma-4b-it** attraverso un'interfaccia unificata di inferenza probabilistica VQA.

| \# | Metodo | Approccio | Riferimento | Implementazione | Output principali |
| --- | --- | --- | --- | --- | --- |
| 1 | **LIME** | Spiegazione locale perturbativa | [marcotcr/lime](https://github.com/marcotcr/lime) | Integrazione ed estensione | Superpixel SLIC, attribuzioni testuali e ablazione multimodale |
| 2 | **Anchors** | Regole locali sufficienti | [SeldonIO/alibi](https://github.com/SeldonIO/alibi) | Integrazione ed estensione | Ancore visuali, regole testuali e analisi di stabilità alla rimozione |
| 3 | **MMCE** | Spiegazione controfattuale | [Wachter et al. (2017)](https://arxiv.org/abs/1711.00399) | Sviluppo originale | Perturbazione greedy di superpixel e parole, analisi del flip della predizione |
| 4 | **SHAP** | Attribuzione basata sui valori di Shapley | [shap/shap](https://github.com/shap/shap) | Integrazione ed estensione | Attribuzioni visuali e testuali, ablazione multimodale |
| 5 | **MultiSHAP** | Analisi delle interazioni cross-modali | [WGLab/MultiSHAP](https://github.com/WGLab/MultiSHAP) | Reimplementazione | Matrice di interazione patch–parola ($I_{\mathrm{CCS}}$) via campionamento Monte Carlo |
| 6 | **MM-SHAP** | Attribuzione multimodale | [jornjan/mmshap-XAI2024](https://github.com/jornjan/mmshap-XAI2024) | Integrazione | Attribuzioni visuali e testuali, importanza relativa delle modalità ($V\text{-SHAP}$ / $T\text{-SHAP}$) |
| 7 | **RISE** | Salienza visuale perturbativa | [eclique/RISE](https://github.com/eclique/RISE) | Reimplementazione | Mappa di salienza, curve Deletion/Insertion (AUC) e ablazione top-10% |
| 8 | **DIME** | Decomposizione multimodale | [pliang279/MultimodalExplanation](https://github.com/pliang279/MultimodalExplanation) | Reimplementazione | Contributi unimodali (UC) e interazioni multimodali (MI) |

### Adattamenti ed estensioni multimodali

Poiché le librerie e le implementazioni di riferimento non risultano direttamente compatibili con MedGemma-4b-it nel task di VQA radiologico a risposta multipla, tutti gli otto metodi sono stati collegati al modello tramite adattatori dedicati all'interfaccia probabilistica VQA (`MedGemmaVQA`). La tabella seguente sintetizza gli interventi implementativi e le estensioni introdotte per ciascun metodo (`✓` = sì, `✗` = no, `—` = non applicabile):

| Metodo | Libreria integrata | Sviluppo | Adattamento VQA | Componente visuale | Componente testuale | Valutazione multimodale nativa | Estensione multimodale |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIME** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **Anchors** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MMCE** | ✗ | Originale | ✓ | ✓ | ✓ | ✓ | — |
| **SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MultiSHAP** | ✗ | Reimplementazione | ✓ | ✓ | ✓ | ✓ | — |
| **MM-SHAP** | ✓ | — | ✓ | ✓ | ✓ | ✓ | — |
| **RISE** | ✗ | Reimplementazione | ✓ | ✓ | ✗ | ✗ | ✗ |
| **DIME** | ✗ | Reimplementazione | ✓ | ✓ | ✓ | ✓ | — |

Le estensioni multimodali comprendono l'analisi di ablazione individuale e congiunta delle evidenze visuali e testuali per **LIME** e **SHAP** e il test di stabilità alla rimozione delle ancore per **Anchors**; per **RISE** sono inoltre incluse le curve di fedeltà Deletion/Insertion e l'ablazione del top-10% dei pixel.

Le spiegazioni non sono necessariamente direttamente confrontabili in termini di magnitudine delle attribuzioni. Per questo motivo, il framework prevede procedure di analisi specifiche per le diverse tipologie di output.

---

## Architettura del framework

Il progetto è organizzato in due fasi principali per separare il carico computazionale:

```mermaid
flowchart TD
    subgraph Input["Dati e Modello"]
        D[("Dataset RadiologyMC<br/>(dataset.py)")]
        M["MedGemma-4b-it<br/>(modello.py)"]
    end

    subgraph Fase1["Fase 1: Generazione Spiegazioni (GPU / HPC)"]
        CLI1["01_run_xai.py"]
        subgraph XAI["XAI_Methods"]
            METHODS["• lime_xai.py<br/>• anchors_xai.py<br/>• mmce_xai.py<br/>• shap_xai.py<br/>• multishap_xai.py<br/>• mmshap_xai.py<br/>• rise_xai.py<br/>• dime_xai.py"]
        end
    end

    subgraph Storage["Output Intermedi"]
        PKL[/"Spiegazioni (.pkl)<br/>Tempi (.csv)"/]
    end

    subgraph Fase2["Fase 2: Analisi e Valutazione (CPU)"]
        CLI2["02_run_analisi.py"]
        EXT["Estrazione e Filtro<br/>(estrazione.py)"]
        CONF["Metriche e Confronto<br/>(confronto.py, metriche.py)"]
        VIS["Visualizzazione Istanza<br/>(visualizza_istanza.py)"]
    end

    subgraph Output["Risultati Finali"]
        TAB[/"Tabelle Comparative<br/>(.csv)"/]
        CHART[/"Grafici di Confronto<br/>(.png, .pdf)"/]
        FIG[/"Figure Qualitative<br/>(.png, .pdf)"/]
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

### Fase 1 — Generazione delle spiegazioni XAI (GPU / HPC)

La prima fase comprende:

1. Caricamento del dataset e delle annotazioni.
2. Inizializzazione del modello MedGemma-4b-it.
3. Esecuzione del metodo XAI selezionato.
4. Generazione delle spiegazioni.
5. Salvataggio degli output sperimentali.

Le elaborazioni possono essere eseguite su GPU, anche in ambienti HPC.

### Fase 2 — Analisi e valutazione comparativa (CPU)

La seconda fase elabora gli output prodotti dai metodi XAI per:

1. Estrarre e uniformare le informazioni sperimentali.
2. Applicare i criteri di selezione del campione.
3. Calcolare le metriche di valutazione.
4. Eseguire i confronti statistici.
5. Generare tabelle e visualizzazioni.
6. Produrre le figure qualitative relative alle singole istanze.

Questa fase è progettata per essere eseguita su CPU, utilizzando gli output precedentemente generati.

---

## Struttura del repository

```text
xai-radiology-vqa/
│
├── 01_run_xai.py                  # CLI per la generazione delle spiegazioni XAI
├── 02_run_analisi.py              # CLI per l'analisi quantitativa e la visualizzazione
├── requirements.txt               # Dipendenze Python
├── LICENSE                        # Licenza MIT
├── README.md                      # Documentazione del progetto (Inglese)
├── README.it.md                   # Documentazione del progetto (Italiano)
│
├── src/
│   ├── dataset.py                 # Caricamento dataset, immagini e annotazioni GT
│   ├── modello.py                 # Wrapper MedGemma-4b-it
│   │
│   ├── metodi/                    # Implementazioni dei metodi XAI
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
│       ├── metriche.py            # Metriche e test statistici
│       ├── estrazione.py          # Estrazione e normalizzazione degli output
│       ├── confronto.py           # Analisi comparative e generazione risultati
│       └── visualizza_istanza.py  # Visualizzazione qualitativa delle spiegazioni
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

Gli script principali consentono l'esecuzione automatizzata delle due fasi, mentre i notebook permettono di esplorare interattivamente le implementazioni e gli output dei singoli metodi.

---

## Installazione

### Requisiti

Per utilizzare il framework sono necessari:

* Python e le dipendenze specificate in `requirements.txt`.
* Accesso al modello MedGemma-4b-it tramite Hugging Face.
* Un ambiente GPU compatibile per la generazione delle spiegazioni XAI.
* Un ambiente CPU per l'elaborazione dei risultati già generati.

### Configurazione dell'ambiente

Clonare il repository:

```bash
git clone <URL_DEL_REPOSITORY>
cd xai-radiology-vqa
```

Creare e attivare un ambiente virtuale:

```bash
python -m venv .venv
source .venv/bin/activate
```

Su Windows:

```powershell
.venv\Scripts\activate
```

Installare le dipendenze:

```bash
pip install -r requirements.txt
```

Scaricare il modello linguistico spaCy utilizzato dalla componente testuale di Anchors:

```bash
python -m spacy download en_core_web_md
```

### Accesso a MedGemma

Per utilizzare il modello è necessario disporre di un account Hugging Face autorizzato ad accedere a `google/medgemma-4b-it`.

Dopo aver accettato le condizioni di accesso previste dal modello, configurare il token Hugging Face:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
```

Il token deve essere mantenuto riservato e non deve essere inserito nei file versionati del repository.

---

## Utilizzo

### 1. Generazione delle spiegazioni XAI (GPU / HPC)

Lo script `01_run_xai.py` costituisce il punto di ingresso per l'esecuzione dei metodi XAI.

Consente di selezionare un singolo metodo oppure di eseguire tutti gli approcci implementati.

#### Esecuzione di un singolo metodo su una singola istanza

```bash
python 01_run_xai.py \
    --metodo DIME \
    --sample-index 3 \
    --output-dir ./output_pkl
```

Questa modalità permette di elaborare una specifica istanza del dataset ed è adatta anche all'esecuzione distribuita mediante job indipendenti in ambienti HPC, ad esempio tramite SLURM array job.

#### Esecuzione di tutti i metodi sull'intero dataset

```bash
python 01_run_xai.py \
    --metodo tutti \
    --start 0 \
    --end 77 \
    --output-dir ./output_pkl \
    --skip-existing
```

L'opzione `--skip-existing` consente di evitare la rigenerazione degli output già disponibili.

#### Output della prima fase

I risultati vengono salvati nella directory specificata mediante `--output-dir`.

La struttura prevede una sottocartella per ciascun metodo:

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

Gli output comprendono file serializzati in formato `.pkl`, contenenti le informazioni prodotte dai metodi per le singole istanze, e i dati relativi ai tempi di esecuzione.

Per l'esecuzione interattiva sono inoltre disponibili notebook dedicati ai singoli metodi nella directory `notebooks/`.

---

### 2. Analisi quantitativa e generazione dei risultati (CPU)

Una volta generati gli output XAI, la pipeline di analisi può essere eseguita senza ripetere le elaborazioni GPU.

Lo script `02_run_analisi.py` si occupa dell'estrazione delle informazioni, del calcolo delle metriche, dei confronti statistici e della generazione delle tabelle e delle figure.

#### Esecuzione completa

```bash
python 02_run_analisi.py \
    --cartella-pkl ./output_pkl \
    --output-dir ./risultati \
    --istanza-esempio 3
```

Il parametro `--istanza-esempio` identifica l'istanza utilizzata per generare le visualizzazioni qualitative dei metodi XAI. I risultati vengono salvati in `tabelle/` (`.csv`), `grafici/` (`.png`, `.pdf`) e `figure_singoli_metodi/` (`.png`, `.pdf`).

#### Visualizzazione di una singola istanza (anche con un solo metodo)

Se è stato eseguito solo un sottoinsieme dei metodi (o un singolo metodo) su una specifica istanza, è possibile generare direttamente le relative figure qualitative senza eseguire l'analisi comparativa completa:

```bash
python 02_run_analisi.py \
    --cartella-pkl ./output_pkl \
    --output-dir ./risultati \
    --istanza-esempio 3 \
    --solo-istanza
```

---

### 3. Notebook interattivi

La directory `notebooks/` raccoglie i notebook Jupyter impiegati durante la fase di **sviluppo del framework, prototipazione e test rapido**:

* `01_LIME.ipynb` – `08_DIME.ipynb`: notebook dedicati a ciascuno degli otto metodi XAI, utilizzabili come esempi interattivi per esplorare il funzionamento dei singoli approcci, eseguire test rapidi su singole istanze e ispezionare gli output intermedi.
* `Analisi_e_confronto.ipynb`: versione interattiva della pipeline di valutazione quantitativa e confronto tra metodi.

Per l'esecuzione completa e riproducibile sull'intero dataset (in particolare in ambienti GPU/HPC), gli script CLI `01_run_xai.py` e `02_run_analisi.py` costituiscono il punto di ingresso consigliato.

---

## Metodologia di valutazione

### Coerenza visuale con la Ground Truth

La valutazione spaziale confronta le regioni evidenziate dai metodi XAI con le annotazioni cliniche di riferimento.

Le metriche principali comprendono:

| Metrica | Descrizione |
| --- | --- |
| **Precision** | Frazione dei pixel selezionati dal metodo appartenenti alla Ground Truth |
| **Recall** | Frazione della Ground Truth coperta dalla spiegazione |
| **IoU** | Rapporto tra l'intersezione e l'unione delle regioni selezionate e annotate |
| **Coverage** | Frazione della superficie complessiva dell'immagine selezionata dal metodo |

Poiché le maschere native dei metodi coprono aree differenti, il confronto diretto tra i metodi dotati di score visuale continuo viene inoltre effettuato **a parità di area selezionata (`top-10%` dei pixel)** e rapportato al riferimento teorico casuale ($\mathrm{IoU}_{\mathrm{caso}}$).

### Confronti statistici e analisi multimodale

* **Confronto tra metodi (`top-10%`):** test appaiato dei ranghi con segno di Wilcoxon con correlazione rango-biseriale e correzione sequenziale di Holm.
* **Analisi per correttezza della risposta:** confronto tra predizioni corrette ed errate mediante test U di Mann--Whitney ($\delta$ di Cliff), test esatto di Fisher per le proporzioni e correzione di Holm.
* **Accordo tra attribuzioni testuali:** normalizzazione per istanza e correlazione di rango di Spearman ($\bar{\rho}$) sui token comuni.
* **Analisi multimodale e tempi:** aggregazione delle grandezze native (quote MM-SHAP, ablazioni LIME/SHAP, controfattuali MMCE, ablazione RISE, interazioni MultiSHAP/DIME) e distribuzione dei tempi di esecuzione per istanza.

---

## Licenza

Questo progetto è distribuito con licenza **MIT** — vedi il file [LICENSE](LICENSE) per i dettagli.