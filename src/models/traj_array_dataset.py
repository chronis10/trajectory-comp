"""
PyTorch Dataset wrapper for pre-sliced trajectory arrays.
Applies per-sample normalisation (mean=0, std=1 per feature per sample).
Used by the BiLSTM train and test pipelines.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class TrajArrayDataset(Dataset):
    def __init__(self, trajectories: np.ndarray, labels: np.ndarray):
        self.labels = torch.tensor(labels, dtype=torch.long)
        trajs = trajectories.astype(np.float32)
        mean  = trajs.mean(axis=1, keepdims=True)   # (N, 1, 5)
        std   = trajs.std(axis=1,  keepdims=True) + 1e-8
        self.features = torch.tensor((trajs - mean) / std, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]