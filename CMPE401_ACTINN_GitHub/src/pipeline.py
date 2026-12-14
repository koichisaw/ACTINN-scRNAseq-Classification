"""Reproducible training and evaluation helpers; no data are downloaded automatically."""
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset
from .actinn_model import Classifier

CLASS_NAMES = ['B cell', 'Granulocyte', 'Monocyte', 'NK cell', 'T cell']


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def validate_inputs(x_train, x_val, y_train, y_val, train_groups=None, val_groups=None):
    assert x_train.ndim == x_val.ndim == 2
    assert x_train.shape[1] == x_val.shape[1] == 2000
    assert len(x_train) == len(y_train) and len(x_val) == len(y_val)
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
    assert np.isin(y_train, range(5)).all() and np.isin(y_val, range(5)).all()
    if train_groups is not None and val_groups is not None:
        overlap = set(map(str, train_groups)) & set(map(str, val_groups))
        if overlap:
            raise ValueError(f'Mouse/sample leakage: {sorted(overlap)}')


def predictions(model, x, device='cpu', batch_size=512):
    model.eval()
    data = torch.from_numpy(np.asarray(x, dtype=np.float32))
    loader = DataLoader(data, batch_size=batch_size)
    output = []
    with torch.no_grad():
        for batch in loader:
            output.append(model(batch.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(output)


def scores(y, predicted, labels=(0,1,3,4)):
    return {
        'Accuracy': accuracy_score(y, predicted),
        'Macro F1': f1_score(y, predicted, labels=list(labels), average='macro', zero_division=0),
        'Balanced Accuracy': balanced_accuracy_score(y, predicted),
    }


def finetune(base_model, x_train, y_train, x_val, y_val,
             lr=1e-4, epochs=20, batch_size=64, weighted=True, seed=42, device='cpu'):
    """Freeze first two Linear layers, tune last two; choose best validation macro F1.
    The validation set is used for model selection and IS NOT an independent test set.
    """
    set_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    for p in model.parameters(): p.requires_grad = False
    linear = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    for layer in linear[-2:]:
        for p in layer.parameters(): p.requires_grad = True
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=5)
    weights = np.zeros(5, dtype=np.float32)
    present = counts > 0
    weights[present] = 1 / np.sqrt(counts[present])
    weights[present] /= weights[present].mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device) if weighted else None)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train.astype(np.float32)),
                                      torch.from_numpy(y_train.astype(np.int64))),
                        batch_size=batch_size, shuffle=True)
    labels = sorted(set(map(int, y_train)) | set(map(int, y_val)))
    history, best_state, best_f1 = [], None, -1.0
    for epoch in range(1, epochs+1):
        model.train(); loss_sum = 0.
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(xb)
        yhat = predictions(model, x_val, device=device)
        f1 = f1_score(y_val, yhat, labels=labels, average='macro', zero_division=0)
        history.append({'Epoch': epoch, 'Training Loss': loss_sum / len(x_train),
                        'Validation Accuracy': accuracy_score(y_val, yhat), 'Validation Macro F1': f1})
        if f1 > best_f1:
            best_f1 = f1; best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def run_baselines(x_train, y_train, x_val):
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                                n_jobs=-1, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', C=1., class_weight='balanced'),
    }
    preds = {}
    for name, clf in classifiers.items():
        clf.fit(x_train, y_train)
        preds[name] = clf.predict(x_val)
    return classifiers, preds
