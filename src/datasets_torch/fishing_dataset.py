"""
PyTorch Dataset for AIS fishing vessel trajectories.

Accepts any pickle produced by get_processed_datasets/:
  - trajectories.pkl          (resampled, 1 record per vessel)
  - static_windows_128.pkl    (non-overlapping 128pt windows)
  - any future pickle that follows the same record schema

Record schema expected:
    features     : (T, 5) float32
    point_labels : (T,)   int32
    label        : int
    traj_id      : str / int
"""

import pickle
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

from .base_dataset import normalize_window


class FishingDataset(Dataset):
    def __init__(self, pickle_path: str, window_size: int = 64):
        super().__init__()
        self.window_size = window_size
        self.num_classes = 2

        path = Path(pickle_path)
        if not path.exists():
            raise FileNotFoundError(f"Pickle not found: {path}")

        with open(path, "rb") as f:
            records = pickle.load(f)

        self.features     = [r["features"]     for r in records]
        self.point_labels = [r["point_labels"] for r in records]
        self.traj_labels  = [r["label"]        for r in records]
        self.traj_ids     = [r.get("traj_id", i) for i, r in enumerate(records)]

        n            = len(self.features)
        n1           = sum(self.traj_labels)
        total_pts    = sum(len(pl) for pl in self.point_labels)
        fishing_pts  = sum(int(pl.sum()) for pl in self.point_labels)

        print(f"Loaded {n} records from {path.name}")
        print(f"  Label 0 (sailing) : {n - n1}")
        print(f"  Label 1 (fishing) : {n1}")
        print(f"  Point-level fishing: {100 * fishing_pts / max(total_pts, 1):.1f}%")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        traj      = self.features[idx]
        pt_labels = self.point_labels[idx]
        T         = len(traj)

        # random window if record is longer than window_size, else use full record
        if T > self.window_size:
            start = np.random.randint(0, T - self.window_size)
        else:
            start = 0

        window      = traj[start:start + self.window_size]
        window_pts  = pt_labels[start:start + self.window_size]
        label       = int(window_pts.mean() >= 0.5)

        x = torch.tensor(normalize_window(window), dtype=torch.float32)
        return x, str(label), label

    def split_by_traj_id(self, test_frac: float = 0.2, seed: int = 42):
        """Split by vessel ID — no vessel appears in both train and test."""
        rng     = np.random.default_rng(seed)
        n       = len(self.features)
        idx     = np.arange(n)
        rng.shuffle(idx)
        n_test  = max(1, int(n * test_frac))
        test_idx  = idx[:n_test].tolist()
        train_idx = idx[n_test:].tolist()
        print(f"  Train: {len(train_idx)}  Test: {len(test_idx)}")
        return train_idx, test_idx

    def get_sample_weights(self, indices: list = None) -> list:
        """Inverse-frequency weights for WeightedRandomSampler."""
        if indices is None:
            indices = list(range(len(self.features)))
        fishing_fracs = [float(self.point_labels[i].mean()) for i in indices]
        eff_labels    = [1 if ff >= 0.5 else 0 for ff in fishing_fracs]
        counts        = {0: max(1, eff_labels.count(0)), 1: max(1, eff_labels.count(1))}
        return [1.0 / counts[l] for l in eff_labels]