"""
traj_gen.py
-----------
Generates synthetic trajectory datasets OR loads real AIS data from the
processed pickle produced by download_data.py.

Each sample returns windows of shape (W, 5):
  col 0: x / lat
  col 1: y / lon
  col 2: speed        (Δdist / Δt, assuming Δt=1 for synthetic)
  col 3: heading      (arctan2 of displacement, radians)
  col 4: turn_rate    (Δheading / Δt)
"""

import numpy as np
try:
    import torch
    from torch.utils.data import Dataset
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    class Dataset:
        pass
import matplotlib.pyplot as plt
import random
import pickle
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering helpers (shared with real data pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def compute_kinematics(xy: np.ndarray) -> np.ndarray:
    """
    Given an (T, 2) array of positions, compute and append kinematics.

    Returns (T, 5): [x, y, speed, heading, turn_rate]
    - speed[0]     = 0  (no previous point)
    - heading[0]   = 0
    - turn_rate[0] = 0

    All Δt = 1 (uniform time steps assumed for synthetic data).
    """
    T = len(xy)
    speed     = np.zeros(T, dtype=np.float64)
    heading   = np.zeros(T, dtype=np.float64)
    turn_rate = np.zeros(T, dtype=np.float64)

    for i in range(1, T):
        dx = xy[i, 0] - xy[i - 1, 0]
        dy = xy[i, 1] - xy[i - 1, 1]
        speed[i]   = np.sqrt(dx**2 + dy**2)
        heading[i] = np.arctan2(dy, dx)

        dh = heading[i] - heading[i - 1]
        dh = (dh + np.pi) % (2 * np.pi) - np.pi   # wrap to [-π, π]
        turn_rate[i] = dh  # Δt = 1

    features = np.stack([xy[:, 0], xy[:, 1], speed, heading, turn_rate], axis=1)
    return features.astype(np.float32)


def normalize_window(window: np.ndarray) -> np.ndarray:
    """
    Center a (W, 5) window:
      - Subtract the first (x, y) from all x, y  → relative positions
      - Speed, heading, turn_rate are left as-is (they are already relative)
    """
    w = window.copy()
    w[:, 0] -= window[0, 0]   # x
    w[:, 1] -= window[0, 1]   # y
    return w


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic dataset
# ─────────────────────────────────────────────────────────────────────────────

class TrajectoryDataset(Dataset):
    def __init__(self, num_trajectories=1000, trajectory_length=512,
                 window_sizes=[16, 32, 64], abnormal_prob=0.1):
        super().__init__()
        self.trajectories = []   # list of (T, 5) numpy arrays
        self.labels = []
        self.descriptions = []
        self.window_sizes = window_sizes
        self.max_window = max(window_sizes)
        self.trajectory_length = trajectory_length
        self.abnormal_prob = abnormal_prob

        # Define trajectory types
        self.normal_patterns = [
            'ship',        # mostly straight with slight noise
            'spiral',      # spiraling outward like search & rescue
            'zigzag',      # side-to-side scan pattern
            'square',      # lawnmower/grid search
            'turning',     # smooth turn or arc
            'decline'      # slow downward slope
        ]
        self.abnormal_patterns = [
            'looping',       # tightly looping path
            'erratic_jump',  # includes sudden unrealistic jumps
            'reverse',       # forward then backward retracing
            'drift_noise'    # random high-noise drifting
        ]

        self.all_patterns = self.normal_patterns + self.abnormal_patterns
        self.pattern_to_label = {p: i for i, p in enumerate(self.all_patterns)}

        for _ in range(num_trajectories):
            if random.random() < self.abnormal_prob:
                pattern = random.choice(self.abnormal_patterns)
            else:
                pattern = random.choice(self.normal_patterns)

            xy = self._generate_xy(pattern)               # (T, 2)
            traj = compute_kinematics(xy)                  # (T, 5)

            self.trajectories.append(traj)
            self.descriptions.append(pattern)
            self.labels.append(self.pattern_to_label[pattern])

    def _generate_xy(self, pattern: str) -> np.ndarray:
        """Generate raw (x, y) positions — identical logic to original code."""
        T = self.trajectory_length

        if pattern == 'ship':
            direction = np.random.randn(2)
            direction = direction / np.linalg.norm(direction)
            xy = np.cumsum(np.tile(direction, (T, 1)) + np.random.randn(T, 2) * 0.1, axis=0)

        elif pattern == 'spiral':
            t = np.linspace(0, 4 * np.pi, T)
            r = np.linspace(1, 20, T)
            xy = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)

        elif pattern == 'zigzag':
            x = np.linspace(0, 100, T)
            y = np.sin(np.linspace(0, 10 * np.pi, T)) * 10
            xy = np.stack([x, y], axis=1)

        elif pattern == 'square':
            side = int(np.sqrt(T))
            steps = []
            for i in range(side):
                y = i * 10
                x_row = np.linspace(0, (side - 1) * 10, side)
                if i % 2 == 0:
                    row = np.stack([x_row, np.full_like(x_row, y)], axis=1)
                else:
                    row = np.stack([x_row[::-1], np.full_like(x_row, y)], axis=1)
                steps.append(row)
            xy = np.concatenate(steps, axis=0)[:T]

        elif pattern == 'turning':
            theta = np.linspace(0, np.pi, T)
            x = np.cumsum(np.cos(theta)) * 2
            y = np.cumsum(np.sin(theta)) * 2
            xy = np.stack([x, y], axis=1)

        elif pattern == 'decline':
            x = np.linspace(0, 100, T)
            y = -0.1 * x + np.random.normal(0, 0.5, size=T)
            xy = np.stack([x, y], axis=1)

        elif pattern == 'looping':
            theta = np.linspace(0, 10 * np.pi, T)
            r = 5 + np.sin(0.5 * theta)
            xy = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)

        elif pattern == 'erratic_jump':
            xy = np.cumsum(np.random.randn(T, 2), axis=0)
            for _ in range(5):
                idx = np.random.randint(100, T - 10)
                xy[idx:idx+10] += np.random.uniform(-30, 30, size=(1, 2))

        elif pattern == 'reverse':
            normal = np.cumsum(np.random.randn(T // 2, 2), axis=0)
            reversed_part = -1 * np.flip(normal, axis=0)
            xy = np.concatenate([normal, reversed_part], axis=0)

        elif pattern == 'drift_noise':
            xy = np.cumsum(np.random.randn(T, 2) * 3, axis=0)
            xy += np.random.normal(scale=10, size=xy.shape)

        else:
            xy = np.cumsum(np.random.randn(T, 2), axis=0)

        return xy.astype(np.float64)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]          # (T, 5)
        description = self.descriptions[idx]
        label = self.labels[idx]

        start_idx = np.random.randint(0, len(traj) - self.max_window)
        windows = []
        for w in self.window_sizes:
            window = traj[start_idx : start_idx + w]   # (w, 5)
            window = normalize_window(window)
            windows.append(torch.tensor(window, dtype=torch.float32))

        return windows, description, label


# ─────────────────────────────────────────────────────────────────────────────
# Real AIS dataset (from download_data.py pickle)
# ─────────────────────────────────────────────────────────────────────────────

class FishingTrajectoryDataset(Dataset):
    """
    Loads real AIS fishing trajectories from the pickle produced by download_data.py.

    Each trajectory is already (target_length, 5) float32.
    Returns fixed-length windows of shape (window_size, 5).
    """

    def __init__(self, pickle_path="data/processed/trajectories.pkl",
                 window_sizes=[64], augment=True):
        super().__init__()
        self.window_sizes = window_sizes
        self.max_window = max(window_sizes)
        self.augment = augment

        pickle_path = Path(pickle_path)
        if not pickle_path.exists():
            raise FileNotFoundError(
                f"Processed data not found at {pickle_path}.\n"
                "Run: python download_data.py"
            )

        with open(pickle_path, "rb") as f:
            records = pickle.load(f)

        self.trajectories  = [r["features"] for r in records]    # list of (T, 5)
        self.point_labels  = [r.get("point_labels", None) for r in records]  # list of (T,) or None
        self.traj_labels   = [r["label"] for r in records]
        self.sources       = [r["source"] for r in records]

        # For the real dataset:
        #   label 0 = sailing/transiting activity window
        #   label 1 = fishing activity window
        # The per-window label is computed from majority of point_labels in the window,
        # so a single trajectory can yield both class-0 and class-1 windows.
        self.pattern_to_label = {0: 0, 1: 1}
        self.num_classes = 2

        # Count trajectory-level labels for info
        fishing_trajs = sum(1 for l in self.traj_labels if l == 1)
        print(f"Loaded {len(self.trajectories)} trajectories from {pickle_path}")
        print(f"  Fishing vessels     : {fishing_trajs}")
        print(f"  Non-fishing vessels : {len(self.trajectories) - fishing_trajs}")
        if any(pl is not None for pl in self.point_labels):
            total_pts = sum(len(pl) for pl in self.point_labels if pl is not None)
            fishing_pts = sum(pl.sum() for pl in self.point_labels if pl is not None)
            print(f"  Fishing activity pts: {int(fishing_pts)}/{total_pts} ({100*fishing_pts/total_pts:.1f}%)")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]          # (T, 5)
        pt_labels = self.point_labels[idx]     # (T,) or None
        T = len(traj)

        if T <= self.max_window:
            start_idx = 0
        else:
            start_idx = np.random.randint(0, T - self.max_window)

        windows = []
        for w in self.window_sizes:
            window = traj[start_idx : start_idx + w]   # (w, 5)
            window = normalize_window(window)
            windows.append(torch.tensor(window, dtype=torch.float32))

        # Per-window label: majority activity in the window slice
        if pt_labels is not None:
            window_pts = pt_labels[start_idx : start_idx + self.max_window]
            label = int(window_pts.mean() >= 0.5)
        else:
            label = self.traj_labels[idx]

        return windows, str(label), label


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    dataset = TrajectoryDataset(
        num_trajectories=6,
        trajectory_length=512,
        window_sizes=[16, 32, 64],
        abnormal_prob=0.3
    )

    feature_names = ["x", "y", "speed", "heading", "turn_rate"]

    for idx in range(len(dataset)):
        windows, description, label = dataset[idx]
        fig, axs = plt.subplots(1, len(windows), figsize=(12, 3))
        for i, window in enumerate(windows):
            x, y = window[:, 0].numpy(), window[:, 1].numpy()
            axs[i].plot(x, y, marker='o', linestyle='-', color='red', linewidth=1)
            axs[i].scatter(x, y, color='black', s=5)
            axs[i].set_title(f"Zoom {i+1}: {len(window)} steps")
            axs[i].axis("equal")
            axs[i].axis("off")
        plt.suptitle(f"Trajectory #{idx} | Type: {description} | Label: {label}")
        plt.tight_layout()
        plt.show()