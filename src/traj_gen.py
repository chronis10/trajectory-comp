import numpy as np
import random
import pickle
from pathlib import Path

try:
    import torch
    from torch.utils.data import Dataset
    _TORCH = True
except ImportError:
    _TORCH = False
    class Dataset:
        pass


def compute_kinematics(xy: np.ndarray) -> np.ndarray:
    """Build (T, 5) feature array from (T, 2) positions. Assumes uniform dt=1."""
    T = len(xy)
    speed = np.zeros(T, dtype=np.float64)
    heading = np.zeros(T, dtype=np.float64)
    turn_rate = np.zeros(T, dtype=np.float64)

    for i in range(1, T):
        dx, dy = xy[i, 0] - xy[i-1, 0], xy[i, 1] - xy[i-1, 1]
        speed[i] = np.sqrt(dx**2 + dy**2)
        heading[i] = np.arctan2(dy, dx)
        dh = heading[i] - heading[i-1]
        turn_rate[i] = (dh + np.pi) % (2 * np.pi) - np.pi

    return np.stack([xy[:, 0], xy[:, 1], speed, heading, turn_rate], axis=1).astype(np.float32)


def normalize_window(window: np.ndarray) -> np.ndarray:
    """Subtract the first point's position so the window starts at the origin."""
    w = window.copy()
    w[:, 0] -= window[0, 0]
    w[:, 1] -= window[0, 1]
    return w


class TrajectoryDataset(Dataset):
    """Synthetic 10-class trajectory dataset used for development and testing."""

    NORMAL_PATTERNS = ["ship", "spiral", "zigzag", "square", "turning", "decline"]
    ABNORMAL_PATTERNS = ["looping", "erratic_jump", "reverse", "drift_noise"]

    def __init__(self, num_trajectories=1000, trajectory_length=512,
                 window_sizes=None, abnormal_prob=0.1):
        super().__init__()
        if window_sizes is None:
            window_sizes = [16, 32, 64]
        self.window_sizes = window_sizes
        self.max_window = max(window_sizes)
        self.trajectory_length = trajectory_length
        self.all_patterns = self.NORMAL_PATTERNS + self.ABNORMAL_PATTERNS
        self.pattern_to_label = {p: i for i, p in enumerate(self.all_patterns)}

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
            d = np.random.randn(2)
            d /= np.linalg.norm(d)
            return np.cumsum(np.tile(d, (T, 1)) + np.random.randn(T, 2) * 0.1, axis=0).astype(np.float64)
        if pattern == "spiral":
            t = np.linspace(0, 4 * np.pi, T)
            r = np.linspace(1, 20, T)
            return np.stack([r * np.cos(t), r * np.sin(t)], 1).astype(np.float64)
        if pattern == "zigzag":
            return np.stack([np.linspace(0, 100, T),
                             np.sin(np.linspace(0, 10 * np.pi, T)) * 10], 1).astype(np.float64)
        if pattern == "square":
            side = int(np.sqrt(T))
            rows = []
            for i in range(side):
                xr = np.linspace(0, (side - 1) * 10, side)
                rows.append(np.stack([xr if i % 2 == 0 else xr[::-1], np.full(side, i * 10)], 1))
            return np.concatenate(rows)[:T].astype(np.float64)
        if pattern == "turning":
            th = np.linspace(0, np.pi, T)
            return np.stack([np.cumsum(np.cos(th)) * 2, np.cumsum(np.sin(th)) * 2], 1).astype(np.float64)
        if pattern == "decline":
            x = np.linspace(0, 100, T)
            return np.stack([x, -0.1 * x + np.random.normal(0, 0.5, T)], 1).astype(np.float64)
        if pattern == "looping":
            th = np.linspace(0, 10 * np.pi, T)
            r = 5 + np.sin(0.5 * th)
            return np.stack([r * np.cos(th), r * np.sin(th)], 1).astype(np.float64)
        if pattern == "erratic_jump":
            xy = np.cumsum(np.random.randn(T, 2), axis=0)
            for _ in range(5):
                idx = np.random.randint(100, T - 10)
                xy[idx:idx + 10] += np.random.uniform(-30, 30, (1, 2))
            return xy.astype(np.float64)
        if pattern == "reverse":
            h = np.cumsum(np.random.randn(T // 2, 2), axis=0)
            return np.concatenate([h, -np.flip(h, 0)]).astype(np.float64)
        # drift_noise / fallback
        xy = np.cumsum(np.random.randn(T, 2) * 3, axis=0)
        return (xy + np.random.normal(scale=10, size=xy.shape)).astype(np.float64)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        start = np.random.randint(0, len(traj) - self.max_window)
        windows = [
            torch.tensor(normalize_window(traj[start:start + w]), dtype=torch.float32)
            for w in self.window_sizes
        ]
        return windows, self.descriptions[idx], self.labels[idx]


class FishingTrajectoryDataset(Dataset):
    """
    Real AIS fishing trajectories loaded from the pickle produced by download_data.py.

    Each trajectory is 512 points with 5 features: lat, lon, speed, heading, turn_rate.
    Windows are labeled by majority activity (fishing=1, sailing=0) within the slice.
    """

    def __init__(self, pickle_path: str = "../data/processed/trajectories.pkl",
                 window_sizes: list = None):
        super().__init__()
        if window_sizes is None:
            window_sizes = [64]
        self.window_sizes = window_sizes
        self.max_window = max(window_sizes)
        self.num_classes = 2

        path = Path(pickle_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Pickle not found: {path}\n"
                "Run: python src/download_data.py"
            )

        with open(path, "rb") as f:
            records = pickle.load(f)

        self.trajectories = [r["features"] for r in records]
        self.point_labels = [r["point_labels"] for r in records]
        self.traj_labels = [r["label"] for r in records]
        self.traj_ids = [r.get("traj_id", i) for i, r in enumerate(records)]

        n = len(self.trajectories)
        n1 = sum(self.traj_labels)
        total_pts = sum(len(pl) for pl in self.point_labels)
        fishing_pts = sum(int(pl.sum()) for pl in self.point_labels)

        print(f"Loaded {n} trajectories from {path}")
        print(f"  Traj label 0 (sailing-majority): {n - n1}")
        print(f"  Traj label 1 (fishing-majority): {n1}")
        print(f"  Point-level fishing: {100 * fishing_pts / total_pts:.1f}%")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        pt_labels = self.point_labels[idx]
        T = len(traj)

        start = np.random.randint(0, max(1, T - self.max_window))

        windows = [
            torch.tensor(normalize_window(traj[start:start + w]), dtype=torch.float32)
            for w in self.window_sizes
        ]

        window_pts = pt_labels[start:start + self.max_window]
        label = int(window_pts.mean() >= 0.5)

        return windows, str(label), label

    def split_by_traj_id(self, test_frac: float = 0.2, seed: int = 42) -> tuple:
        """
        Split by trajectory index so no vessel appears in both train and test.
        Returns (train_indices, test_indices).
        """
        rng = np.random.default_rng(seed)
        n = len(self.trajectories)
        idx = np.arange(n)
        rng.shuffle(idx)
        n_test = max(1, int(n * test_frac))
        test_idx = idx[:n_test].tolist()
        train_idx = idx[n_test:].tolist()
        print(f"  Train trajectories: {len(train_idx)}")
        print(f"  Test trajectories: {len(test_idx)}")
        return train_idx, test_idx

    def get_sample_weights(self, indices: list = None) -> list:
        """
        Inverse-frequency weights for WeightedRandomSampler.
        Classifies each trajectory as fishing-majority or sailing-majority
        using per-point labels, then weights by 1/class_count.
        Sailing-dominated trajectories are upweighted to fix the imbalance.
        """
        if indices is None:
            indices = list(range(len(self.trajectories)))

        fishing_fracs = [float(self.point_labels[i].mean()) for i in indices]
        eff_labels = [1 if ff >= 0.5 else 0 for ff in fishing_fracs]

        counts = {
            0: max(1, eff_labels.count(0)),
            1: max(1, eff_labels.count(1)),
        }
        return [1.0 / counts[l] for l in eff_labels]