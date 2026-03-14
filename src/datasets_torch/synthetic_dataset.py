"""
Synthetic 10-class trajectory dataset for development and smoke-testing.
Does not require any downloaded data.
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset

from .base_dataset import compute_kinematics, normalize_window


class SyntheticTrajectoryDataset(Dataset):
    NORMAL_PATTERNS   = ["ship", "spiral", "zigzag", "square", "turning", "decline"]
    ABNORMAL_PATTERNS = ["looping", "erratic_jump", "reverse", "drift_noise"]

    def __init__(self, num_trajectories=1000, trajectory_length=512,
                 window_sizes=None, abnormal_prob=0.1):
        super().__init__()
        if window_sizes is None:
            window_sizes = [16, 32, 64]
        self.window_sizes      = window_sizes
        self.max_window        = max(window_sizes)
        self.trajectory_length = trajectory_length
        self.all_patterns      = self.NORMAL_PATTERNS + self.ABNORMAL_PATTERNS
        self.pattern_to_label  = {p: i for i, p in enumerate(self.all_patterns)}

        self.trajectories, self.labels, self.descriptions = [], [], []
        for _ in range(num_trajectories):
            pattern = (random.choice(self.ABNORMAL_PATTERNS)
                       if random.random() < abnormal_prob
                       else random.choice(self.NORMAL_PATTERNS))
            self.trajectories.append(compute_kinematics(self._gen(pattern)))
            self.labels.append(self.pattern_to_label[pattern])
            self.descriptions.append(pattern)

    def _gen(self, pattern: str) -> np.ndarray:
        T = self.trajectory_length
        if pattern == "ship":
            d = np.random.randn(2); d /= np.linalg.norm(d)
            return np.cumsum(np.tile(d, (T, 1)) + np.random.randn(T, 2) * 0.1, axis=0).astype(np.float64)
        if pattern == "spiral":
            t = np.linspace(0, 4*np.pi, T); r = np.linspace(1, 20, T)
            return np.stack([r*np.cos(t), r*np.sin(t)], 1).astype(np.float64)
        if pattern == "zigzag":
            return np.stack([np.linspace(0, 100, T), np.sin(np.linspace(0, 10*np.pi, T))*10], 1).astype(np.float64)
        if pattern == "square":
            side = int(np.sqrt(T)); rows = []
            for i in range(side):
                xr = np.linspace(0, (side-1)*10, side)
                rows.append(np.stack([xr if i%2==0 else xr[::-1], np.full(side, i*10)], 1))
            return np.concatenate(rows)[:T].astype(np.float64)
        if pattern == "turning":
            th = np.linspace(0, np.pi, T)
            return np.stack([np.cumsum(np.cos(th))*2, np.cumsum(np.sin(th))*2], 1).astype(np.float64)
        if pattern == "decline":
            x = np.linspace(0, 100, T)
            return np.stack([x, -0.1*x + np.random.normal(0, 0.5, T)], 1).astype(np.float64)
        if pattern == "looping":
            th = np.linspace(0, 10*np.pi, T); r = 5 + np.sin(0.5*th)
            return np.stack([r*np.cos(th), r*np.sin(th)], 1).astype(np.float64)
        if pattern == "erratic_jump":
            xy = np.cumsum(np.random.randn(T, 2), axis=0)
            for _ in range(5):
                idx = np.random.randint(100, T-10)
                xy[idx:idx+10] += np.random.uniform(-30, 30, (1, 2))
            return xy.astype(np.float64)
        if pattern == "reverse":
            h = np.cumsum(np.random.randn(T//2, 2), axis=0)
            return np.concatenate([h, -np.flip(h, 0)]).astype(np.float64)
        xy = np.cumsum(np.random.randn(T, 2)*3, axis=0)
        return (xy + np.random.normal(scale=10, size=xy.shape)).astype(np.float64)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj  = self.trajectories[idx]
        start = np.random.randint(0, len(traj) - self.max_window)
        windows = [
            torch.tensor(normalize_window(traj[start:start+w]), dtype=torch.float32)
            for w in self.window_sizes
        ]
        return windows, self.descriptions[idx], self.labels[idx]