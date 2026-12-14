"""ACTINN-compatible MLP architecture for loading supplied PyTorch checkpoints.

Adapted from the publicly available ACTINN-PyTorch implementation:
https://github.com/SindiLab/ACTINN-PyTorch
Original paper: Ma & Pellegrini, Bioinformatics (2020).
"""
import torch
from torch import nn

class Classifier(nn.Module):
    def __init__(self, input_size: int = 2000, output_dim: int = 5):
        super().__init__()
        self.classifier_sequential = nn.Sequential(
            nn.Linear(input_size, 100), nn.ReLU(),
            nn.Linear(100, 50), nn.ReLU(),
            nn.Linear(50, 25), nn.ReLU(),
            nn.Linear(25, output_dim),
        )

    def forward(self, x):
        return self.classifier_sequential(x)


def load_checkpoint(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = Classifier(input_size=ckpt['input_size'], output_dim=ckpt['output_dim'])
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.to(device).eval()
    return model, ckpt
