# CENG313 Introduction to Data Science - Project
## Competition: [CAFA 6 Protein Function Prediction](https://www.kaggle.com/competitions/cafa-6-protein-function-prediction)

---

## 1. Group Members

**Group 48**

| Member Name | Student ID | GitHub Username | Assignment 2 Primary Responsibilities |
| :--- | :--- | :--- | :--- |
| `Çağatay Aslan` | `23118080003` | `@cgtya` | DIAMOND homology search, GO DAG true-path propagation, evaluation pipeline, similarity-gated adaptive ensemble |
| `Mehmet Samet Sümer` | `24118080005` | `@Keynekei` | `ESM-2 650M` & `ProtT5-XL` embedding extraction, 5-fold GPU PLM models (`PLMCosineKNN`, `PLMResidualMLP`, `PLMLabelGraphMLP`, `PLMMultiModalFusionNet`) |

---

## 2. Project Overview & Chosen Competition

The Critical Assessment of Functional Annotation 6 (CAFA 6) challenge on Kaggle focuses on predicting the biological functions of proteins from their amino acid sequences. Protein function is represented through Gene Ontology (GO) terms organized as a Directed Acyclic Graph (DAG) across three independent sub-ontologies (aspects):

1. **MFO (Molecular Function Ontology):** Molecular-level activities performed by a gene product (e.g., catalytic or binding activity).
2. **BPO (Biological Process Ontology):** Larger biological programs accomplished by multiple molecular activities (e.g., DNA repair, signal transduction).
3. **CCO (Cellular Component Ontology):** Cellular structures and locations where a protein performs its function (e.g., nucleus, plasma membrane, mitochondrion).

### Evaluation Metric
Predictions are evaluated using the weighted maximum F-measure ($F_{\max}$) computed over a range of decision thresholds $t \in [0, 1]$, weighted by Information Accretion ($IA$) values so that predicting rare, highly specific functional terms carries greater weight than predicting broad root terms.

---

## 3. Dataset Description

| File | Description |
| :--- | :--- |
| `Train/train_sequences.fasta` | Amino acid sequences of training proteins in standard UniProt FASTA format (`sp\|` and `tr\|` headers). |
| `Train/train_terms.tsv` | Ground-truth annotations mapping `EntryID` to `term` (`GO:XXXXXXX`) and `aspect` (`BPO`, `CCO`, `MFO`). |
| `Train/train_taxonomy.tsv` | Mapping of each training protein to its source organism's NCBI Taxonomy ID (`taxon_id`). |
| `Train/go-basic.obo` | Gene Ontology graph structure defining `is_a` and `part_of` parent-child hierarchy relationships. |
| `IA.tsv` | Information Accretion ($IA$) specificity weights for each GO term. |
| `Test/testsuperset.fasta` | Target protein sequences for which GO term probabilities must be predicted. |
| `Test/testsuperset-taxon-list.tsv` | Reference list of target organism NCBI Taxonomy IDs and species names. |

---

## 4. Methodology

### Assignment 1: Exploratory Data Analysis (EDA) & Baselines
1. **Exploratory Data Analysis (`assignment1_eda_baseline.ipynb`):**
   - Inspected protein sequence length distributions across training and test sets, missing values, and canonical 20 amino acid compositions.
   - Analyzed annotation balance across `BPO`, `CCO`, and `MFO` sub-ontologies.
   - Visualized the severe **long-tail label distribution** (log-log frequency curve) and label cardinality per protein.
   - Examined organism taxonomy diversity (`train_taxonomy.tsv`) and Information Accretion ($IA$) weight distributions (`IA.tsv`).
2. **Feature Engineering (`src/data.py` -> `ProteinFeatureExtractor`):**
   - **Amino Acid Composition (AAC):** 20 canonical amino acid relative frequencies + non-standard residue fraction + $\log(1 + L)$ sequence length.
   - **Sequence $k$-mers:** Character $n$-gram ($k \in \{2, 3\}$ dipeptide and tripeptide) TF-IDF features.
   - **Taxonomic Indicators:** One-hot encoding of the top-50 most frequent NCBI Taxonomy IDs.
3. **Baseline Models (`src/models.py`):**
   - **Baseline 0 (`NaiveFrequencyBaseline`):** Lower-bound reference model assigning empirical training prior probabilities of the top-$K$ GO terms to every protein.
   - **Baseline 1 (`RidgeMultilabelBaseline`):** Fast L2-regularized multi-output linear classifier trained on AAC + $k$-mer TF-IDF + Taxonomy features.
   - **Baseline 2 (`TorchMLPBaseline`):** GPU accelerated 3-layer Multi-Layer Perceptron (`Linear -> BatchNorm -> GELU -> Dropout`) trained with `BCEWithLogitsLoss`.

### Assignment 2: Proposed Solution (`assignment2_solution.ipynb`)
Building on the same 80/20 holdout split (`random_state=42`: `65,923` train with internal 5-fold CV / `16,481` All Val / `16,115` Clean Val without exact-sequence duplicates), we expanded the target set to an aspect-balanced **Top-1500** (`700 P`, `400 C`, `400 F`) and built a four-stage modular pipeline:
1. **GO DAG True-Path Propagation (`src/ontology.py`):** Parses `go-basic.obo` (`40,122` active terms, `68,999` `is_a` + `part_of` edges), propagates ground-truth annotations upward, and enforces monotonic bottom-up probability propagation after every model (`0` true-path violations).
2. **Sequence Homology & Taxonomy Prior (`src/homology.py`):** Runs leak-free `--ultra-sensitive` `DIAMOND` alignment against the training split only, damped with an Empirical Bayes organism taxonomy prior (`m=2`) and tuned per aspect on 5-fold OOF (`P: alpha=125, k=15`; `C: alpha=300, k=35`; `F: alpha=250, k=50`).
3. **Enriched Sequence Models (`src/features.py`, `src/models.py`):** Extracts `3,302` sequence features (physicochemical properties, 19-aa transmembrane windows, N/C-terminal profiles, top-200 taxonomy, and `(2,3)`-mer TF-IDF) for 5-fold `FastRidgeMultilabel` and PyTorch `ResidualMLPClassifier`.
4. **Dual-PLM Embeddings & 5-Fold PLM Models (`src/embeddings.py`, `src/plm_models.py`):** Extracts sliding-window `ESM-2 650M` (`1280`-d) and `ProtT5-XL` (`1024`-d) embeddings and trains five 5-fold models: `PLM Ridge`, `PLMCosineKNN` (`0.4 ESM-2 + 0.6 ProtT5`), `PLMResidualMLP`, `PLMLabelGraphMLP`, and gated 3-tower `PLMMultiModalFusionNet`.
5. **Similarity-Gated Adaptive Ensemble (`src/ensemble.py`):** Learns separate model weights and probability calibration across five DIAMOND sequence-identity regimes (`no-hit`, `<35%`, `35-60%`, `60-85%`, `>=85%`) on 5-fold OOF (`bucket_power_cal`), verified with 5-fold nested meta-CV and fixed OOF thresholds (`P=0.21`, `C=0.31`, `F=0.31`).

---

## 5. Validation Results Summary

> **Evaluation Status:** *Competition closed — evaluated on a held-out split.* (Late submissions are not accepted and private test labels are withheld. All scores below use the same 20% holdout split of `16,481` proteins with `random_state=42`; Assignment 2 also reports `Clean Val` (`16,115` proteins) after removing `366` exact-sequence duplicates.)

### Assignment 1 Baselines (Top-300 Raw Labels)

| Model | Features Used | Mean Validation $F_{\max}$ (Unweighted) | Mean Validation $F_{\max}$ (IA-Weighted) | Optimal Threshold $t^*$ |
| :--- | :--- | :---: | :---: | :---: |
| **0. Naive Frequency Prior** | None (Empirical Priors) | 0.242246 | 0.238117 | 0.05 |
| **1. Ridge Linear Baseline** | AAC + (2,3)-mer TF-IDF + Taxon | 0.336527 | 0.328197 | 0.17 |
| **2. PyTorch MLP Baseline** | AAC + (2,3)-mer TF-IDF + Taxon | 0.369472 | 0.360862 | 0.23 |

### Assignment 2 Progression (Top-1500 CAFA Propagated Protocol)

| Stage / Model | 5-Fold OOF IA-$F_{\max}$ | All Val IA-$F_{\max}$ (16,481) | Clean Val IA-$F_{\max}$ (16,115) | P / C / F (All Val IA) |
| :--- | :---: | :---: | :---: | :---: |
| Assignment 1 Best — PyTorch MLP *(Top-300 Raw)* | - | 0.3609 | - | 0.1491 / 0.3985 / 0.5350 |
| Taxonomy Prior (EB, `m=2`) | 0.2737 | 0.2760 | 0.2750 | 0.1297 / 0.3380 / 0.3602 |
| Fast Ridge (5-Fold, 3,302d) | 0.3268 | 0.3270 | 0.3257 | 0.1708 / 0.4321 / 0.3781 |
| Residual MLP (5-Fold, No PLM) | 0.3761 | 0.3855 | 0.3832 | 0.2157 / 0.4983 / 0.4423 |
| PLM Ridge (5-Fold) | 0.4365 | 0.4369 | 0.4366 | 0.2861 / 0.5087 / 0.5160 |
| DIAMOND Global (`alpha=50, k=20`) | 0.4530 | 0.4639 | 0.4625 | 0.3587 / 0.4898 / 0.5431 |
| DIAMOND Aspect-Tuned + TaxPrior | 0.4639 | 0.4742 | 0.4729 | 0.3619 / 0.5038 / 0.5569 |
| PLM Cosine k-NN (`0.4 ESM-2 + 0.6 ProtT5`) | 0.4819 | 0.4915 | 0.4902 | 0.3663 / 0.5435 / 0.5647 |
| Phase-3 Adaptive Ensemble (No PLM) | 0.4832 | 0.4933 | 0.4918 | 0.3697 / 0.5427 / 0.5674 |
| PLM Label-Graph MLP (5-Fold, IA-BCE) | 0.4816 | 0.4935 | 0.4924 | 0.3579 / 0.5572 / 0.5654 |
| PLM Residual MLP (5-Fold) | 0.4853 | 0.4936 | 0.4926 | 0.3572 / 0.5589 / 0.5647 |
| PLM MultiModal FusionNet (5-Fold) | 0.4831 | 0.4948 | 0.4934 | 0.3484 / 0.5733 / 0.5627 |
| PLM-Only Ensemble (4 PLM Models) | 0.5078 | 0.5135 | 0.5124 | 0.3833 / 0.5764 / 0.5810 |
| Full Static Ensemble (`power`) | 0.5138 | 0.5210 | 0.5198 | 0.3979 / 0.5790 / 0.5860 |
| **Phase-4 Full Adaptive Ensemble (`bucket_power_cal`)** | **0.5155** *(Nested CV: **0.5135**)* | **0.5215** *(Fixed OOF $t^*$: **0.5214**)* | **0.5204** *(Fixed OOF $t^*$: **0.5203**)* | **0.3975 / 0.5802 / 0.5869** |

- **Key Highlights:** Unweighted validation $F_{\max}$ reaches **`0.5407`**, final predictions have **`0` GO DAG true-path violations**, and `no-hit` proteins (`8.22%` of validation) improve from `0.3159` (DIAMOND) and `0.3745` (Phase-3 Adaptive) to **`0.4720`** (`+0.0975` over Phase-3).
- **Leaderboard Context:** The 1st-place CAFA 6 private leaderboard score is `0.52430` (ZhuLab GOAlpha). Note that Kaggle's private leaderboard evaluates prospective newly annotated proteins over the full GO ontology, whereas our held-out evaluation uses a random 80/20 split over Top-1500 terms without external databases (AlphaFold/UniProt-GOA/PubMed).

---

## 6. Modular Repository Structure

```text
GROUP48_CENG313/
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA & baseline models
├── assignment2_solution.ipynb       # Assignment 2: End-to-end solution, ablations & plots
├── requirements.txt
├── src/
│   ├── __init__.py                  # Unified package exports
│   ├── data.py                      # FASTA/TSV loaders, deterministic splits, Top-1500 targets
│   ├── ontology.py                  # go-basic.obo DAG parser & True-Path propagation
│   ├── homology.py                  # DIAMOND search wrapper, AspectTunedDiamondPredictor, TaxonomyPrior
│   ├── features.py                  # 3,302-dim enriched sequence & taxonomy feature extractor
│   ├── models.py                    # Assignment 1 baselines + 5-fold FastRidge & ResidualMLP
│   ├── embeddings.py                # Sliding-window ESM-2 650M & ProtT5-XL embedding extractor
│   ├── plm_models.py                # PLMCosineKNN, PLMResidualMLP, PLMLabelGraphMLP, PLMMultiModalFusionNet
│   ├── ensemble.py                  # PerAspectWeightedEnsemble, SimilarityGatedEnsemble, bucket eval
│   ├── utils.py                     # Fast vectorized F_max metric & visualization helpers
│   ├── eval_phase12.py              # Reproducible Phase 1+2 CLI (DIAMOND + GO DAG)
│   ├── eval_phase3.py               # Reproducible Phase 3 CLI (sequence models + adaptive ensemble)
│   └── eval_plm.py                  # Reproducible Phase 4 CLI (5-fold PLM models + full ensemble)
├── data/                            # Competition files (gitignored)
└── outputs/                         # Cached splits, embeddings, OOF/Val predictions (gitignored)
```

---

## 7. How to Reproduce & Run

### 1. Environment & Data Setup
1. Clone the repository, create a virtual environment, and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Install the compatible PyTorch build for your system from [pytorch.org](https://pytorch.org/get-started/locally/), and ensure `diamond` (`>= 2.1`) is available on your `PATH` (for regenerating sequence alignments).
2. Download and extract the competition dataset into `data/cafa-6-protein-function-prediction/`:
   ```bash
   kaggle competitions download -c cafa-6-protein-function-prediction -p data/cafa-6-protein-function-prediction
   unzip data/cafa-6-protein-function-prediction/cafa-6-protein-function-prediction.zip -d data/cafa-6-protein-function-prediction
   ```

### 2. Running the Notebooks
- **Assignment 1:** Open and run `assignment1_eda_baseline.ipynb`.
- **Assignment 2:** Open and run `assignment2_solution.ipynb` (`Restart & Run All`).
  - With `USE_CACHED_ARTIFACTS = True` (default), the notebook loads cached Phase 1–4 artifacts from `outputs/` and recomputes all verification checks, metric tables, and figures live (CPU or GPU).
  - With `USE_CACHED_ARTIFACTS = False`, it invokes the full end-to-end training pipeline automatically.

### 3. Reproducing the Full Pipeline from Scratch via CLI
```bash
# Phase 1+2: Splits, GO DAG propagation, DIAMOND alignments & Top-300 / Top-1500 baselines
python -m src.eval_phase12

# Phase 3: Aspect-tuned DIAMOND, 5-fold enriched Ridge & Residual MLP, Phase-3 ensemble
python -m src.eval_phase3

# Phase 4: Dual-PLM embeddings (GPU recommended) + 5-fold PLM models & full adaptive ensemble
python -m src.embeddings --model esm2_t33_650m
python -m src.embeddings --model prott5_xl
python -m src.eval_plm
```

---
