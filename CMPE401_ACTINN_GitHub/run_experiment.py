"""Run the mouse immune-cell adaptation experiment with prepared input files.

Required input .npz keys: X_train, y_train, X_validation, y_validation,
train_mouse_ids, validation_mouse_ids. Data are not distributed here.

Usage: python run_experiment.py --data data/mouse_split.npz
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from src.actinn_model import load_checkpoint
from src.pipeline import (validate_inputs, predictions, scores, finetune,
                          run_baselines, CLASS_NAMES)

p = argparse.ArgumentParser()
p.add_argument('--data', required=True, help='prepared .npz file (see README)')
p.add_argument('--output', default='outputs')
p.add_argument('--epochs', type=int, default=20)
a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
d = np.load(a.data, allow_pickle=False)
required = ['X_train', 'y_train', 'X_validation', 'y_validation', 'train_mouse_ids', 'validation_mouse_ids']
missing = [k for k in required if k not in d.files]
if missing:
    raise ValueError(f'Missing data keys: {missing}. Consult README for export instructions.')
xtr = d['X_train'].astype(np.float32); ytr = d['y_train'].astype(np.int64)
xva = d['X_validation'].astype(np.float32); yva = d['y_validation'].astype(np.int64)
validate_inputs(xtr, xva, ytr, yva, d['train_mouse_ids'], d['validation_mouse_ids'])
base, base_ckpt = load_checkpoint('models/ACTINN_immune_baseline.pt')
print('Checkpoint input:', base_ckpt['input_size'], 'classes:', base_ckpt['class_names'])
assert base_ckpt['class_names'] == CLASS_NAMES, 'Label order mismatch'
ft, history = finetune(base, xtr, ytr, xva, yva, epochs=a.epochs)
history.to_csv(out/'fine_tuning_history.csv', index=False)
models, base_preds = run_baselines(xtr, ytr, xva)
all_preds = {'Original ACTINN': predictions(base, xva),
             'Fine-tuned ACTINN': predictions(ft, xva), **base_preds}
labels = sorted(set(ytr.tolist()) | set(yva.tolist()))
results = pd.DataFrame([{'Model': n, **scores(yva, pred, labels=labels)} for n,pred in all_preds.items()])
results.to_csv(out/'model_comparison.csv', index=False)
print(results.to_string(index=False))
ax = results.set_index('Model')[['Accuracy', 'Macro F1', 'Balanced Accuracy']].plot.bar(rot=15, ylim=(0,1.05), figsize=(9,5))
ax.set_ylabel('Validation score'); plt.tight_layout(); plt.savefig(out/'model_comparison.png', dpi=200); plt.close()
fig, axes = plt.subplots(2,2,figsize=(12,10))
for ax,(name,pred) in zip(axes.flat, all_preds.items()):
    ConfusionMatrixDisplay.from_predictions(yva,pred,labels=labels,
        display_labels=[CLASS_NAMES[i] for i in labels],xticks_rotation=45,cmap='Blues',colorbar=False,ax=ax)
    ax.set_title(name)
plt.tight_layout(); plt.savefig(out/'confusion_matrices.png',dpi=200); plt.close()
ft_ckpt = dict(base_ckpt)
ft_ckpt.update(model_state_dict={k:v.detach().cpu() for k,v in ft.state_dict().items()},
               validation_accuracy=float(results.loc[results.Model=='Fine-tuned ACTINN','Accuracy'].iloc[0]),
               validation_macro_f1=float(results.loc[results.Model=='Fine-tuned ACTINN','Macro F1'].iloc[0]),
               training_cells=len(ytr),validation_cells=len(yva),
               fine_tuning_method='freeze first 2 Linear layers; sqrt inverse-frequency class weights; Adam lr=1e-4')
torch.save(ft_ckpt,out/'ACTINN_mouse_finetuned.pt')
for name,clf in models.items():
    joblib.dump(clf,out/('random_forest.joblib' if name=='Random Forest' else 'svm.joblib'))
print('Saved outputs to',out)
