"""
AIS Vessel Type Codes — Reference:
  ITU-R M.1371-5 (2014), Annex 8, Table 52 "Type of ship and cargo type"
  https://www.itu.int/rec/R-REC-M.1371/en

  Cross-checked against:
  NOAA MarineCadastre AIS data dictionary:
  https://coast.noaa.gov/data/marinecadastre/ais/AIS_Tech_Specs.pdf

Key corrections vs previous version:
  - Cargo:     added 75-79 (reserved + "no additional info" = 79)
  - Tanker:    added 86-88 (reserved), 89 already present
  - Passenger: added 65-68 (reserved), 69 already present
  - Tug:       changed from 31/32 → 52
                 31 = "vessel towing"  (operational status, not vessel type)
                 32 = "towing, length>200m or breadth>25m" (same)
                 52 = "tug" (actual vessel type)
  - 9-class:   completely re-labelled
                 old "law"(50) "special"(51,52) "military"(55) were all wrong
                 correct: military=35, pilot=50, SAR=51, law_enforcement=55
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# ITU-R M.1371-5 Table 52 — complete group mappings used in this project
# ---------------------------------------------------------------------------

# 3-class: coarse vessel type (most common in literature)
#   cargo     : 70-79  (70=all cargo, 71-74=hazmat A-D, 75-78=reserved, 79=no info)
#   tanker    : 80-89  (80=all tanker, 81-84=hazmat A-D, 85-88=reserved, 89=no info)
#   fishing   : 30     (fishing vessel)
_MAP_3 = {
    **{c: 0 for c in range(70, 80)},   # cargo
    **{c: 1 for c in range(80, 90)},   # tanker
    30: 2,                              # fishing
}

# 6-class: adds passenger, sailing, tug
#   passenger : 60-69  (60=all, 61-64=hazmat A-D, 65-68=reserved, 69=no info)
#   sailing   : 36     (sailing vessel — ITU Table 52, code 36)
#   tug       : 52     (tug — ITU Table 52, code 52)
#   NOTE: 31="vessel towing", 32="towing>200m" are operational codes,
#         NOT the same as a tug vessel (52). Previous version used 31/32 wrongly.
_MAP_6 = {
    **{c: 0 for c in range(70, 80)},   # cargo
    **{c: 1 for c in range(80, 90)},   # tanker
    30: 2,                              # fishing
    **{c: 3 for c in range(60, 70)},   # passenger
    36: 4,                              # sailing
    52: 5,                              # tug
}

# 9-class: adds military, pilot, SAR/law-enforcement
#   military        : 35  (military ops — ITU Table 52, code 35)
#   pilot           : 50  (pilot vessel — ITU Table 52, code 50)
#   law_enforcement : 55  (law enforcement vessel — ITU Table 52, code 55)
#   NOTE: previous version had 50→"law", 51→"special", 55→"military" — all wrong.
#         51 = search and rescue, not "special"; 55 = law enforcement, not "military".
#         35 = military, was not mapped at all.
#   SAR (51) grouped with law_enforcement (55) because both are rare in NOAA data;
#   keeping them separate would produce near-empty classes and hurt macro F1.
_MAP_9 = {
    **{c: 0 for c in range(70, 80)},   # cargo
    **{c: 1 for c in range(80, 90)},   # tanker
    30: 2,                              # fishing
    **{c: 3 for c in range(60, 70)},   # passenger
    36: 4,                              # sailing
    52: 5,                              # tug
    35: 6,                              # military
    50: 7,                              # pilot vessel
    51: 8, 55: 8,                       # SAR + law enforcement (grouped, see note above)
}

_LABEL_NAMES = {
    3: ["cargo", "tanker", "fishing"],
    6: ["cargo", "tanker", "fishing", "passenger", "sailing", "tug"],
    9: ["cargo", "tanker", "fishing", "passenger", "sailing", "tug",
        "military", "pilot", "sar_law"],
}


class AISDataset(Dataset):
    def __init__(self, csv_path, window_size=64, min_traj_len=65,
                 num_classes=3, max_windows=None):
        """
        Parameters
        ----------
        csv_path      : path to CSV with columns MMSI, BaseDateTime, LAT, LON, VesselType
        window_size   : number of AIS points per trajectory window (default 64)
        min_traj_len  : minimum AIS points a vessel must have to be included;
                        must be > window_size (default 65)
        num_classes   : 3, 6, or 9 — selects the label mapping above
        max_windows   : if set, randomly subsample to this many windows (seed=42)
        """
        assert num_classes in (3, 6, 9), "num_classes must be 3, 6, or 9"

        print(f"Loading AIS data from {csv_path}...")

        self.window_size      = window_size
        self.num_classes      = num_classes
        self.trajectories     = []
        self.labels           = []
        self.pattern_to_label = {name: i
                                 for i, name in enumerate(_LABEL_NAMES[num_classes])}

        mapping = {3: _MAP_3, 6: _MAP_6, 9: _MAP_9}[num_classes]

        df = pd.read_csv(csv_path).sort_values(['MMSI', 'BaseDateTime'])

        skipped_short  = 0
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
                # vessel type exists but not in our chosen class set — skip
                # (e.g. pleasure craft (37), HSC (40-49), etc.)
                continue

            label = mapping[ship_type]
            traj  = group[['LON', 'LAT']].values
            stride = max(1, window_size // 2)

            for i in range(0, len(traj) - window_size, stride):
                window = traj[i:i + window_size]
                self.trajectories.append(window - window[0])  # centre at origin
                self.labels.append(label)

        if skipped_short:
            print(f"  Skipped {skipped_short} vessels with < {min_traj_len} points")
        if skipped_notype:
            print(f"  Skipped {skipped_notype} vessels with unparseable VesselType")

        # Optional subsample
        if max_windows is not None and len(self.trajectories) > max_windows:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(self.trajectories), size=max_windows, replace=False)
            self.trajectories = [self.trajectories[i] for i in idx]
            self.labels       = [self.labels[i]       for i in idx]
            print(f"  Subsampled to {max_windows} windows (seed=42)")

        print(f"Loaded {len(self.trajectories)} trajectory windows")
        if self.labels:
            unique, counts = np.unique(self.labels, return_counts=True)
            label_keys = _LABEL_NAMES[num_classes]
            for lbl, cnt in zip(unique, counts):
                print(f"  {label_keys[lbl]}: {cnt}")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        return (torch.tensor(self.trajectories[idx], dtype=torch.float32),
                self.labels[idx])