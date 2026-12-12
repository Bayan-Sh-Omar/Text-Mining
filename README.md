# News Classification Across Datasets and Text Lengths

Code for the course project *"How much does multi-class classification accuracy change when text-mining models are transferred between different news datasets and run on texts of different lengths?"*

The project compares classical, deep-learning, transformer and embedding classifiers on **AG News**, **BBC News** and **20 Newsgroups**, then measures cross-dataset transfer, a hybrid (pooled) training set and the effect of text length.

## Contents

| File | What it does | Runs | GPU |
|---|---|---|---|
| `00_EDA_Preprocessing.ipynb` | Data quality (duplicates, leakage), class balance, text and token lengths, frequent words, word clouds | once (all 3 datasets) | no |
| `01_Classical_ML.ipynb` | TF-IDF (word 1–2 + char 3–5 grams) + Multinomial NB, Complement NB, Logistic Regression, Linear SVM; preprocessing ablation | per dataset | no |
| `02_Deep_Learning_BiLSTM_CNN.ipynb` | GloVe 300d + BiLSTM and TextCNN (PyTorch) | per dataset | yes |
| `03_Transformer_DeBERTa_v3.ipynb` | Fine-tuning `microsoft/deberta-v3-base` | per dataset | yes |
| `04_ModernBERT.ipynb` | Fine-tuning `answerdotai/ModernBERT-base` (up to 1,024 tokens) | per dataset | yes |
| `05_Embeddings_SetFit_LLM.ipynb` | E5 / BGE sentence embeddings + Logistic Regression, and embedding zero-shot (sections A–B). Sections C–D (SetFit, LLM zero-shot) were tried but are not reported | per dataset | yes |
| `06_Comparison.ipynb` | Reads all results and builds the comparison tables and figures | once | no |
| `07_CrossDataset_Hybrid_Length.ipynb` | Cross-dataset transfer, leave-one-dataset-out, hybrid dataset, accuracy by length, truncation curve | once | yes |
| `run_notebooks.py` | Optional: runs the notebooks from the command line | – | – |
| `requirements.txt` | Library list | – | – |

Every notebook contains the same shared core:
* `load_data()`: loads the official splits, applies light cleaning, drops empty and duplicate texts, removes training texts that also appear in the test set, and makes a stratified 90/10 train/validation split. The official test set is used only for the final evaluation.
* `evaluate()`: computes all metrics (accuracy, macro/micro/weighted P-R-F1, Cohen's κ, MCC, ROC-AUC, PR-AUC, log-loss, …), draws the plots, and appends one row per model to `all_results.csv`.

Datasets are downloaded automatically: AG News (`fancyzhx/ag_news`) and BBC News (`SetFit/bbc-news`) from Hugging Face, 20 Newsgroups from scikit-learn (headers, footers and quotes removed). GloVe vectors and model weights are downloaded on first use.

## Installation

### Option A: Google Colab (used for all reported results)
1. Upload the `.ipynb` files to Google Drive and open them with Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (not needed for 00, 01 and 06).
3. Each notebook installs its missing packages in its first code cells (`!pip install ...`) and mounts Google Drive.

### Option B: local machine
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A CUDA GPU with about 16 GB of memory is needed for notebooks 02–05 and 07. Without Google Drive, all outputs are written to `./TextClassificationProject/`.

## Running

The configuration is the first code cell of each notebook. Seed `42` is used everywhere.

**Colab:** for notebooks 01–05, set
```python
DATASET = "ag_news"   # then "bbc", then "20ng"
```
and choose **Runtime → Run all** once for each of the three values. Notebooks 00, 06 and 07 run once without changes.

**Command line** (same result, executed copies saved in `./executed/`):
```bash
python run_notebooks.py                                 # whole pipeline (18 runs)
python run_notebooks.py --notebooks 01 --datasets bbc   # a single run
python run_notebooks.py --dry-run                       # print the plan only
```

Recommended order: `00` → `01`–`05` (each for `ag_news`, `bbc`, `20ng`) → `06` → `07`. Notebook 07 does not depend on 01–06.

Long runs save their progress to Drive: notebooks 03 and 04 resume from the last checkpoint, and notebook 07 skips experiments that have already finished. To continue after a Colab disconnect, simply **Run all** again.

## Outputs

**The `results/` folder of this repository contains the outputs of the reported runs**, including results that are not shown in the report: confusion matrices, per-class precision / recall / F1, ROC and PR curves, training curves and the preprocessing ablation. The `cache/` and `checkpoints/` folders are not included because of their size; they are recreated automatically when the notebooks run.

When the notebooks run, everything is written to `MyDrive/TextClassificationProject/`:

```
results/
  all_results.csv                     one row per (dataset, model), written by notebooks 01–05
  summary_<dataset>.csv               full metric table per dataset (notebook 06)
  final_f1_macro_table.csv            macro-F1, model × dataset (notebook 06)
  <dataset>_classical_ablation.csv    preprocessing ablation (notebook 01)
  <dataset>_<model>_per_class.csv     per-class precision / recall / F1
  <dataset>_<model>_history.csv       training curves (notebooks 02–04)
  eda_*.csv                           data quality and token-length tables (notebook 00)
  crossdomain_results.csv             every cross-dataset run (notebook 07)
  crossdomain_predictions.csv         per-document predictions with text length (notebook 07)
  crossdomain_truncation.csv          truncation curve (notebook 07)
  xd_transfer_drop.csv, xd_generalisation.csv, xd_accuracy_by_length.csv
  figures/                            confusion matrices, ROC/PR curves, comparison and cross-dataset plots
cache/                                GloVe vectors, sentence embeddings, BiLSTM/TextCNN weights
checkpoints/                          transformer checkpoints (deleted after a successful run)
```

## Where each result in the report comes from

| Report item | Notebook | File |
|---|---|---|
| Table 1 (datasets after cleaning) | 00 | printed by `load_data()`; length statistics in section 7 |
| Table 2 (label harmonisation) | 07 | section 5 |
| Table 3 (methods and settings) | 01–05 | configuration cells |
| Table 4, Figure 1 (in-domain results) | 01–05 → 06 | `summary_<dataset>.csv` |
| Figure 2 (macro-F1 vs inference time) | 06 | `summary_<dataset>.csv` (`inference_ms_per_sample`) |
| Figure 3 (transfer matrices) | 07 | `crossdomain_results.csv`, `figures/xd_transfer_matrices.png` |
| Table 5 (transfer summary) | 07 | `xd_transfer_drop.csv` |
| Figure 4 (confusion matrices, AG News → 20NG) | 07 | `crossdomain_predictions.csv`, `figures/xd_confusion_ag_news_to_20ng.png` |
| Table 6 (in-domain / transfer / leave-one-out / hybrid) | 07 | `xd_generalisation.csv` |
| Table 7 (macro-F1 by text length) | 07 | `xd_accuracy_by_length.csv` |
| Figure 5 (truncation curve) | 07 | `crossdomain_truncation.csv`, `figures/xd_truncation_curve.png` |

The figures in the report were redrawn in a uniform style from these CSV files; the notebooks produce equivalent versions under `results/figures/`.

## Notes

* Results come from a single seed (42) on shared Colab T4 hardware. Small differences between runs, and in particular different training and inference times, are expected.
* AG News transformers are trained for 1 (DeBERTa) or 2 (ModernBERT) epochs because of the free-GPU time limit.
* If DeBERTa-v3 produces a `NaN` loss, set `FP16 = False` in its configuration cell.
* If ModernBERT fails to load, run `!pip install -U transformers` (version 4.48 or newer) and restart the runtime.
