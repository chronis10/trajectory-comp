import numpy as np
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import random


class TrajectoryDataset(Dataset):
    def __init__(self, num_trajectories=1000, trajectory_length=512,
                 window_sizes=[16, 32, 64], abnormal_prob=0.1):
        super().__init__()
        self.trajectories = []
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
        self.pattern_to_label = {p: i for i, p in enumerate(self.all_patterns)}  # <--- ADD THIS


        for _ in range(num_trajectories):
            # Sample normal or abnormal trajectory based on probability
            if random.random() < self.abnormal_prob:
                pattern = random.choice(self.abnormal_patterns)
            else:
                pattern = random.choice(self.normal_patterns)

            traj = self.generate_pattern(pattern)

            self.trajectories.append(traj)
            self.descriptions.append(pattern)
            #self.labels.append(0 if pattern in self.normal_patterns else 1)
            self.labels.append(self.pattern_to_label[pattern])

    def generate_pattern(self, pattern):
        T = self.trajectory_length

        if pattern == 'ship':
            # Straight-ish path with slight directional noise
            direction = np.random.randn(2)
            direction = direction / np.linalg.norm(direction)
            traj = np.cumsum(np.tile(direction, (T, 1)) + np.random.randn(T, 2) * 0.1, axis=0)

        elif pattern == 'spiral':
            # Expanding spiral
            t = np.linspace(0, 4 * np.pi, T)
            r = np.linspace(1, 20, T)
            x = r * np.cos(t)
            y = r * np.sin(t)
            traj = np.stack([x, y], axis=1)

        elif pattern == 'zigzag':
            # Side-to-side scan
            x = np.linspace(0, 100, T)
            y = np.sin(np.linspace(0, 10 * np.pi, T)) * 10
            traj = np.stack([x, y], axis=1)

        elif pattern == 'square':
            # Grid pattern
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
            traj = np.concatenate(steps, axis=0)[:T]

        elif pattern == 'turning':
            # Smooth turning arc
            theta = np.linspace(0, np.pi, T)
            x = np.cumsum(np.cos(theta)) * 2
            y = np.cumsum(np.sin(theta)) * 2
            traj = np.stack([x, y], axis=1)

        elif pattern == 'decline':
            # Declining slope
            x = np.linspace(0, 100, T)
            y = -0.1 * x + np.random.normal(0, 0.5, size=T)
            traj = np.stack([x, y], axis=1)

        elif pattern == 'looping':
            # Repeated loops
            theta = np.linspace(0, 10 * np.pi, T)
            r = 5 + np.sin(0.5 * theta)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            traj = np.stack([x, y], axis=1)

        elif pattern == 'erratic_jump':
            # Sudden jumps
            traj = np.cumsum(np.random.randn(T, 2), axis=0)
            for _ in range(5):
                idx = np.random.randint(100, T - 10)
                traj[idx:idx+10] += np.random.uniform(-30, 30, size=(1, 2))

        elif pattern == 'reverse':
            # Move forward then reverse
            normal = np.cumsum(np.random.randn(T // 2, 2), axis=0)
            reversed_part = -1 * np.flip(normal, axis=0)
            traj = np.concatenate([normal, reversed_part], axis=0)

        elif pattern == 'drift_noise':
            # High-variance drift
            traj = np.cumsum(np.random.randn(T, 2) * 3, axis=0)
            traj += np.random.normal(scale=10, size=traj.shape)

        else:
            # Default fallback
            traj = np.cumsum(np.random.randn(T, 2), axis=0)

        return traj

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        description = self.descriptions[idx]
        label = self.labels[idx]

        start_idx = np.random.randint(0, len(traj) - self.max_window)
        windows = []
        for w in self.window_sizes:
            window = traj[start_idx : start_idx + w]
            window = window - window[0]  # center
            windows.append(torch.tensor(window, dtype=torch.float32))

        return windows, description, label


# -------------------------------
# Visualization for sanity check
# -------------------------------
if __name__ == "__main__":
    dataset = TrajectoryDataset(
        num_trajectories=6,
        trajectory_length=512,
        window_sizes=[16, 32, 64],
        abnormal_prob=0.1  # Set desired abnormal frequency here
    )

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
        plt.suptitle(f"Trajectory #{idx} | Type: {description} | Label: {'abnormal' if label else 'normal'}")
        plt.tight_layout()
        plt.show()
