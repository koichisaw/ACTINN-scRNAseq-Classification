# ACTINN fine-tuning for cross-dataset single-cell RNA-seq classification

**CMPE 401 self-defined project · Koichi Saw · UBC Okanagan · 2026**

An open-source ACTINN multilayer perceptron (MLP) was reproduced on its bundled immune-cell example data, then evaluated and adapted for **mouse spleen immune-cell classification** using labeled Tabula Muris Senis data. We compared the original network, a fine-tuned network, Random Forest, and RBF-kernel SVM.

> **Evaluation caveat:** The mouse results below are on a **mouse-disjoint validation partition** that was also used for checkpoint selection, **not an untouched independent test set**. They should not be presented as unbiased final test performance. The original ACTINN example accuracy comes from a separate random split of its example data. The full original Colab notebook and raw mouse feature/metadata export were not part of the supplied archive; this repository supplies a clean runnable implementation but a line-by-line audit of the original data-processing workflow remains necessary.

## Results

### Mouse immune-cell validation results

| Model | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Original ACTINN | 0.8641 | 0.5645 | 0.8145 |
| Fine-tuned ACTINN | **0.9943** | **0.9743** | **0.9741** |
| Random Forest | 0.9905 | 0.9363 | 0.8961 |
| SVM (RBF) | 0.9924 | 0.9523 | 0.9238 |

The original ACTINN example dataset yielded accuracy **0.9933** and macro F1 **0.9891** on a separate 70/15/15 random cell split. This is not an equivalent external assessment.

Mouse validation: **1,052 cells from 4 mice**, separate from **2,675 fine-tuning cells from 9 mice**. Four labels are represented in the mouse data (B cell, granulocyte, NK cell, T cell); **monocytes were absent**. Mouse macro F1 is computed over the four represented classes, and should not be compared as if it were a five-class score.

The key observed change was improved T-cell recall: **49/179 (27.4%)** for original ACTINN versus **179/179 (100%)** on the fine-tuned validation predictions. This improvement does not eliminate concerns about model-selection bias, small rare-class counts, and cross-species preprocessing.

![Validation comparison](results/model_comparison.png)

![Confusion matrices](results/confusion_matrices.png)

## Method overview

1. Start from ACTINN's pretrained MLP with fully connected dimensions **2,000 → 100 → 50 → 25 → 5**, ReLU between hidden layers, and raw logits as outputs.
2. Preserve the original gene order and preprocessing: library-size normalization to 10,000 counts, `log1p`, and the stored training-derived means/scales.
3. Prepare labeled external mouse expression with consistent gene mapping. Retain mouse-level group identifiers.
4. Fine-tune the **last two `Linear` layers**, freezing the first two. Use Adam (`lr=0.0001`), class-weighted cross-entropy (square-root inverse class frequency among observed training classes), 64-cell batches, and 20 epochs. Choose weights using validation macro F1.
5. Train Random Forest (200 trees, balanced weights) and RBF SVM (C=1, balanced weights) on the same mouse training matrix. Report accuracy, four-class macro F1, balanced accuracy, and confusion matrices on the same mouse validation matrix.

The repository script implements this experimental design based on the documented workflow. Because the original notebook was not supplied, an identical numerical result upon rerun is **not guaranteed** without matching the original feature preparation, class mapping, library versions, and random state. The saved checkpoints and plotted historical results were supplied by the project author.

## Repository layout

```text
CMPE401_ACTINN_GitHub/
├── README.md
├── requirements.txt
├── run_experiment.py
├── src/
│   ├── actinn_model.py
│   └── pipeline.py
├── notebooks/
│   └── export_mouse_split.py
├── models/
│   ├── ACTINN_immune_baseline.pt
│   └── ACTINN_mouse_finetuned.pt
├── results/
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   └── ACTINN_GSE224259_predictions.csv
└── data/
    └── README.md
```

## Setup (Google Colab or local Python)

Use Python 3.10+ (3.11 recommended). In a Colab code cell:

```python
!git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
%cd YOUR_REPO
%pip install -r requirements.txt
```

Replace the placeholder repository URL with your actual GitHub link after uploading. For local use:

```bash
python -m pip install -r requirements.txt
```

### Run with a prepared labeled mouse dataset

**Required:** provide `data/mouse_split.npz` with six arrays:

- `X_train` — `(2675, 2000)` `float32` transformed gene features;
- `y_train` — `(2675,)` integer labels in the class order below;
- `X_validation` — `(1052, 2000)` transformed features;
- `y_validation` — `(1052,)` integer labels;
- `train_mouse_ids` — `(2675,)` mouse identifiers, aligned to `X_train`;
- `validation_mouse_ids` — `(1052,)` mouse identifiers, aligned to `X_validation`.

The model's original output order is **0=B cell, 1=Granulocyte, 2=Monocyte, 3=NK cell, 4=T cell**. Only indices `0,1,3,4` occur in the documented mouse subset. **Never relabel 0–3** without updating the model output mapping.

For datasets already loaded in the original Colab session, see [`notebooks/export_mouse_split.py`](notebooks/export_mouse_split.py) for an export cell. It requires access to the original arrays and group indices, and explicitly checks no mouse IDs overlap.

```bash
python run_experiment.py --data data/mouse_split.npz --output outputs --epochs 20
```

Generated outputs include an evaluation CSV, training history, both figures, new fine-tuned weights and serialized RF/SVM estimators. Do not run this command against an unlabeled gene matrix: classification metrics require authentic labels.

### Inspect existing checkpoint without training

```python
from src.actinn_model import load_checkpoint
model, metadata = load_checkpoint('models/ACTINN_immune_baseline.pt')
print(model)
print(metadata['class_names'])
```

Existing `.pt` files are model artifacts and should be loaded **only from trusted sources**. The original checkpoint stores gene names, class names, scaling statistics, and normalization metadata; the fine-tuned checkpoint stores only its weights, model dimensions and evaluation metadata. For inference with the fine-tuned checkpoint, use the *original checkpoint's preprocessing metadata* in exactly the same gene order. The CLI's newly generated checkpoint includes it for convenience.

## Reproducibility and data leakage

- **Mouse-disjoint split:** the notebook reported 9 training mice / 4 validation mice, with no overlap. The current repository's runner rechecks this using supplied group IDs.
- **Feature scaling:** frozen training-derived/external model normalization statistics should be used. Any fresh gene selection or scaler fitting on all mouse data before splitting can leak validation information; the original preprocessing history should be audited before asserting this cannot have occurred.
- **Validation is not test:** best epoch was chosen by validation macro F1. Final validation scores can be optimistic and are not an unbiased estimate of generalization. An untouched mouse-disjoint test group would be preferable if additional biological replicates permit.
- **Class distribution:** B cells dominate and granulocytes are very rare; therefore accuracy alone is insufficient. Macro F1 and per-class recall are reported; interpret rare classes with care.
- **Cross-species transfer:** human-to-mouse gene mapping, expression-platform variation, and tissue differences can affect performance.
- **Model selection:** if hyperparameters are tuned using the validation set, evaluate the final locked model on a third, untouched group of mice. Do not retroactively relabel the already-consulted validation partition as the independent test set.

## Data sources

- **ACTINN example data and original implementation:** https://github.com/mafeiyang/ACTINN (see `test_data/train_set.csv.gz` and `train_label.txt.gz`).
- **ACTINN PyTorch implementation (architecture reference):** https://github.com/SindiLab/ACTINN-PyTorch.
- **Tabula Muris Senis:** external labeled mouse spleen single-cell dataset (download the appropriate public release and retain original metadata and mouse identifiers).
- **GSE224259:** unlabeled external prediction dataset; the included CSV reports predictions but is **not** an independent accuracy evaluation.
- **GSE303787:** iPSC-derived spinal neural-cell expression profiles, investigated separately; **not used** for the reported mouse immune-cell model evaluation. https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE303787

For large source data, use upstream repositories instead of committing copies to GitHub; record download accession/version and metadata used for analysis.

## Scope and future work

The current experiments evaluate immune-cell annotation across datasets, including mouse fine-tuning. They do **not** demonstrate a validated iPSC/spinal neural-cell classifier. Future work could recover barcode-level neural-cell annotations for GSE303787, perform neural cell-type classification with properly separated biological replicates, and benchmark an adapted architecture. This was discussed as a possible directed-studies extension.

## Citation and attribution

- Ma, F. & Pellegrini, M. (2020). **ACTINN: automated identification of cell types in single cell RNA sequencing.** *Bioinformatics*, 36(2), 533–538. https://doi.org/10.1093/bioinformatics/btz592
- The architecture in `src/actinn_model.py` follows the publicly available ACTINN-PyTorch design. Credit the original ACTINN authors and the PyTorch repository authors when publishing or submitting the code. Check and comply with the upstream repositories' licenses before redistributing adapted implementation code.

## Academic integrity / project status

This project reproduces and adapts an open-source architecture rather than claiming invention of a new neural-network design. Disclose any use of AI assistance in coding or documentation according to the course's requirements. The specific historical experiment files are supplied by the student; source-data export, independent-test validation, and full preprocessing audit are not yet included in this package.
