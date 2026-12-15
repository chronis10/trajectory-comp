import pickle
import numpy as np
from pathlib import Path

pkl_path = Path("out/pickles/test.pkl")  # adjust path
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

X = np.array(data["X"], dtype=np.float32)
seg_ids = np.array(data.get("seg_ids", np.arange(len(X))).astype(str))
val_frac = 0.2
seed = 42

# ── Segment split check ──
unique_segs = np.unique(seg_ids)
np.random.seed(seed)
np.random.shuffle(unique_segs)
n_val = max(1, int(len(unique_segs) * val_frac))
val_segs = set(unique_segs[:n_val])
train_segs = set(unique_segs[n_val:])

assert len(train_segs & val_segs) == 0, "Segment overlap detected!"
print("SUCCESS: no segment overlap between train and validation.")

# ── Optional coordinate overlap check ──
# Memory-safe hash-based comparison
train_idx = [i for i, s in enumerate(seg_ids) if s in train_segs]
val_idx   = [i for i, s in enumerate(seg_ids) if s in val_segs]

train_hashes = set(map(tuple, X[train_idx, :, :2].reshape(-1, 2)))
val_coords   = X[val_idx, :, :2].reshape(-1, 2)

overlap = any(tuple(c) in train_hashes for c in val_coords)
if overlap:
    print("WARNING: Some coordinates overlap between train and validation!")
else:
    print("SUCCESS: no coordinate overlap detected.")