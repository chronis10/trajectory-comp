"""
AIS Vessel Type Codes — Reference:
  ITU-R M.1371-5 (2014), Annex 8, Table 52 "Type of ship and cargo type"
  https://www.itu.int/rec/R-REC-M.1371/en

Window balancing:
  - Caps each class to MAX_WINDOWS_PER_CLASS (default 2000) after windowing
  - Guarantees equal class representation regardless of vessel ping rate
  - max_windows parameter removed — balance is per class, not global
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

MAX_WINDOWS_PER_CLASS = 2000

_MAP_3 = {
    **{c: 0 for c in range(70, 80)},
    **{c: 1 for c in range(80, 90)},
    30: 2,
}

_MAP_6 = {
    **{c: 0 for c in range(70, 80)},
    **{c: 1 for c in range(80, 90)},
    30: 2,
    **{c: 3 for c in range(60, 70)},
    36: 4,
    52: 5,
}

_MAP_9 = {
    **{c: 0 for c in range(70, 80)},
    **{c: 1 for c in range(80, 90)},
    30: 2,
    **{c: 3 for c in range(60, 70)},
    36: 4,
    52: 5,
    35: 6,
    50: 7,
    51: 8, 55: 8,
}

_LABEL_NAMES = {
    3: ["cargo", "tanker", "fishing"],
    6: ["cargo", "tanker", "fishing", "passenger", "sailing", "tug"],
    9: ["cargo", "tanker", "fishing", "passenger", "sailing", "tug",
        "military", "pilot", "sar_law"],
}


class AISDataset(Dataset):
    def __init__(self, csv_path, window_size=64, min_traj_len=65, num_classes=3):
        assert num_classes in (3, 6, 9), "num_classes must be 3, 6, or 9"
        print(f"  Loading {csv_path} ({num_classes}-class)...")

        self.window_size      = window_size
        self.num_classes      = num_classes
        self.trajectories     = []
        self.labels           = []
        self.pattern_to_label = {name: i
                                 for i, name in enumerate(_LABEL_NAMES[num_classes])}

        mapping    = {3: _MAP_3, 6: _MAP_6, 9: _MAP_9}[num_classes]
        label_keys = _LABEL_NAMES[num_classes]
        df         = pd.read_csv(csv_path).sort_values(['MMSI', 'BaseDateTime'])

        skipped_short = 0
        skipped_notype = 0

        for _, group in df.groupby('MMSI'):
            if len(group) < min_traj_len:
                skipped_short += 1
                continue
            try:
                ship_type = int(group['VesselType'].iloc[0])
            except (ValueError, TypeError):
                skipped_notype += 1
                continue
            if ship_type not in mapping:
                continue

            label  = mapping[ship_type]
            traj   = group[['LON', 'LAT']].values
            stride = max(1, window_size // 2)

            for i in range(0, len(traj) - window_size, stride):
                window = traj[i:i + window_size]
                self.trajectories.append(window - window[0])
                self.labels.append(label)

        if skipped_short:
            print(f"    Skipped {skipped_short} vessels (< {min_traj_len} pts)")
        if skipped_notype:
            print(f"    Skipped {skipped_notype} vessels (bad VesselType)")

        # Per-class cap — fixes imbalance from variable ping rates
        windows_per_class = {}
        for i, label in enumerate(self.labels):
            windows_per_class.setdefault(label, []).append(i)

        print(f"    Raw windows per class:")
        for lbl in sorted(windows_per_class.keys()):
            print(f"      {label_keys[lbl]:12s}: {len(windows_per_class[lbl]):,}")

        rng          = np.random.default_rng(42)
        kept_indices = []
        for lbl, idxs in windows_per_class.items():
            n      = min(len(idxs), MAX_WINDOWS_PER_CLASS)
            chosen = rng.choice(idxs, size=n, replace=False)
            kept_indices.extend(chosen.tolist())

        rng.shuffle(kept_indices)
        self.trajectories = [self.trajectories[i] for i in kept_indices]
        self.labels       = [self.labels[i]       for i in kept_indices]

        print(f"    After cap ({MAX_WINDOWS_PER_CLASS}/class): {len(self.trajectories):,} windows")
        unique, counts = np.unique(self.labels, return_counts=True)
        for lbl, cnt in zip(unique, counts):
            print(f"      {label_keys[lbl]:12s}: {cnt:,}")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        return (torch.tensor(self.trajectories[idx], dtype=torch.float32),
                self.labels[idx])