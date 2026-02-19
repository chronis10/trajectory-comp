import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os

###############
# AIS Dataset #
###############

class AISTrajectoryDataset(Dataset):
    """
    Loads AIS trajectories for unsupervised VQ-VAE training.
    Returns same format as TrajectoryDataset: ([windows], description, label)

      - Filters out stationary vessels (moored/anchored ships that GPS-jitter in place)
      - Filters out GPS glitches (single-step jumps that are physically impossible)
    Without this filter the model trains on noise and learns nothing about vessel motion.
    """
    def __init__(self, csv_path, window_size=64, min_traj_len=65, max_windows=None):
        print(f"  Loading {os.path.basename(csv_path)}...", end=' ')
        self.trajectories = []

        df = pd.read_csv(csv_path).sort_values(['MMSI', 'BaseDateTime'])

        skipped_stationary = 0
        skipped_glitch     = 0
        kept               = 0

        for _, group in df.groupby('MMSI'):
            if len(group) < min_traj_len:
                continue

            traj   = group[['LON', 'LAT']].values.astype(np.float64)
            stride = max(1, window_size // 2)

            for i in range(0, len(traj) - window_size, stride):
                window = traj[i:i + window_size]

                # Filter 1: skip stationary / nearly-stationary vessels
                # total_displacement < 0.005 degrees of 500m ovr the whole window
                # A vessel that barely moved is useless for motion learning!!
                total_displacement = np.linalg.norm(window[-1] - window[0])
                if total_displacement < 0.005:
                    skipped_stationary += 1
                    continue

                # Filter 2: skip GPS glitches
                # A single step > 0.5 degrees at 50km in one AIS ping = physically impossible
                diffs    = np.diff(window, axis=0)
                max_step = np.linalg.norm(diffs, axis=1).max()
                if max_step > 0.5:
                    skipped_glitch += 1
                    continue

                self.trajectories.append(window - window[0])
                kept += 1

        print(f"{kept:,} windows kept  "
              f"(skipped {skipped_stationary:,} stationary, {skipped_glitch:,} glitches)")

        if max_windows and len(self.trajectories) > max_windows:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(self.trajectories), size=max_windows, replace=False)
            self.trajectories = [self.trajectories[i] for i in idx]
            print(f"  → Subsampled to {max_windows:,} windows")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj_tensor = torch.tensor(self.trajectories[idx], dtype=torch.float32)
        return ([traj_tensor], "", 0)