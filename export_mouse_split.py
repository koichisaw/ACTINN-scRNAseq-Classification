"""Paste the contents of this script into a Colab code cell, after Step 11.

Requires user-produced variables X_finetune, X_validation, y_finetune,
y_validation, groups, and group-aware index arrays tr/va (or train_idx/val_idx).
DO NOT assume these arrays match unless assertions pass.
"""
import numpy as np
from pathlib import Path

xtr = np.asarray(X_finetune, dtype=np.float32)
xva = np.asarray(X_validation, dtype=np.float32)
ytr = np.asarray(y_finetune, dtype=np.int64)
yva = np.asarray(y_validation, dtype=np.int64)

# Derive mouse IDs from the exact same index arrays used when constructing X_finetune/X_validation.
# Verify this alignment against your original Colab notebook before running.
tr_idx = np.asarray(tr, dtype=int)
va_idx = np.asarray(va, dtype=int)
g = np.asarray(groups)
assert len(tr_idx) == len(xtr) == len(ytr)
assert len(va_idx) == len(xva) == len(yva)
assert set(map(str,g[tr_idx])).isdisjoint(set(map(str,g[va_idx])))
assert xtr.shape[1] == xva.shape[1] == 2000
assert np.isfinite(xtr).all() and np.isfinite(xva).all()
assert set(np.unique(np.r_[ytr,yva])).issubset({0,1,2,3,4})

Path('data').mkdir(exist_ok=True)
np.savez_compressed('data/mouse_split.npz',
    X_train=xtr, X_validation=xva, y_train=ytr, y_validation=yva,
    train_mouse_ids=g[tr_idx].astype(str), validation_mouse_ids=g[va_idx].astype(str))
print('Mouse-disjoint prepared data exported to data/mouse_split.npz')
