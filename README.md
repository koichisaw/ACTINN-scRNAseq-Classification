# CMPE 401 — Self-Defined Project: ACTINN

Koichi Saw | University of British Columbia Okanagan

## Project Overview

This project investigates cross-dataset generalization and transfer learning for immune cell classification using single-cell RNA sequencing (scRNA-seq) data and a PyTorch implementation of ACTINN.

## Complete Project

[Access the project documentation, source code, trained models, and experimental results](./CMPE401_ACTINN_GitHub/)

## Key Results

| Model | Validation Accuracy | Macro F1 |
|---|---:|---:|
| Original ACTINN | 86.41% | 56.45% |
| Random Forest | 99.05% | 93.63% |
| SVM | 99.24% | 95.23% |
| Fine-tuned ACTINN | 99.43% | 97.43% |

## Conclusion

Fine-tuning improved classification performance on the target dataset, particularly for previously misclassified immune cell populations.

Results are based on mouse-level held-out validation, not an independent final test. The original input matrix is not included, and exact reproducibility has not been independently verified.

## Project Resources

- [Detailed README](./CMPE401_ACTINN_GitHub/README.md)
- [Source code](./CMPE401_ACTINN_GitHub/src/)
- [Trained models](./CMPE401_ACTINN_GitHub/models/)
- [Experimental results](./CMPE401_ACTINN_GitHub/results/)
- [Data preparation](./CMPE401_ACTINN_GitHub/data/)
