# Data folder

The required `mouse_split.npz` is **not** included because the original per-cell feature matrix, labels and mouse metadata were not in the supplied results ZIP. See `../notebooks/export_mouse_split.py` to export it from the original Colab runtime.

If the Colab runtime was reset, re-create the input features from the raw source using the exact gene order and scaling parameters in `models/ACTINN_immune_baseline.pt`; recover the original mouse metadata and group split. Do **not** reconstruct labels or mouse IDs from model predictions.

Document the original raw download/accession, species/gene mapping, filtering, and preprocessing before asserting an exact reproducibility result.
