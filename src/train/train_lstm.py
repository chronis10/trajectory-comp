"""
train_lstm.py
-------------
Trains the BiLSTM baseline on any fishing trajectory pickle.
Saves checkpoint + test_idx so lstm_clas.py can evaluate on the same split.

Usage (from project root):
    python src/train/train_lstm.py --data data/processed/trajectories.pkl
    python src/train/train_lstm.py --data data/processed/static_windows_128.pkl
    python src/train/train_lstm.py --mock
    python src/train/train_lstm.py --epochs 50
"""

import argparse
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets_torch import FishingDataset
from models         import BiLSTMClassifier, TrajArrayDataset

# ── Hyperparameters ───────────────────────────────────────────────────────────
BATCH_SIZE  = 16
EPOCHS      = 100
LR          = 1e-4
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
INPUT_DIM   = 5
NUM_CLASSES = 2
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

_ROOT     = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = _ROOT / "trained" / "lstm.pth"


def load_data(data_path: str):
    """
    Load pickle, split by vessel ID, return TrajArrayDataset pairs.
    Uses per-window point_labels for labeling — works correctly for
    resampled, static, and dynamic window pickles.
    Variable-length windows are zero-padded to the longest in the dataset.
    """
    ds = FishingDataset(data_path)
    train_idx, test_idx = ds.split_by_traj_id(test_frac=0.2, seed=42)

    # pad variable-length windows to max length in dataset
    lengths      = [len(f) for f in ds.features]
    max_len      = max(lengths)
    all_features = np.zeros((len(ds.features), max_len, 5), dtype=np.float32)
    for i, f in enumerate(ds.features):
        all_features[i, :len(f)] = f

    all_labels = np.array([
        int(np.array(ds.point_labels[i]).mean() >= 0.5)
        for i in range(len(ds.features))
    ])

    train_ds = TrajArrayDataset(all_features[train_idx], all_labels[train_idx])
    test_ds  = TrajArrayDataset(all_features[test_idx],  all_labels[test_idx])
    return train_ds, test_ds, test_idx


def make_mock_data(n=123, seq_len=512, seed=0):
    rng     = np.random.default_rng(seed)
    trajs   = rng.standard_normal((n, seq_len, INPUT_DIM)).astype(np.float32)
    labels  = rng.integers(0, 2, size=n).astype(np.int64)
    idx     = rng.permutation(n)
    n_train = int(0.8 * n)
    return (TrajArrayDataset(trajs[idx[:n_train]], labels[idx[:n_train]]),
            TrajArrayDataset(trajs[idx[n_train:]], labels[idx[n_train:]]),
            idx[n_train:].tolist())


def make_loader(ds, train=True):
    sampler = None
    if train:
        labels_np      = ds.labels.numpy()
        class_counts   = np.bincount(labels_np)
        sample_weights = (1.0 / class_counts.astype(float))[labels_np]
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.float),
            num_samples=len(ds), replacement=True)
    return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler,
                      shuffle=(sampler is None and train), num_workers=0)


def train_model(train_ds, epochs, seed=0):
    torch.manual_seed(seed)
    labels_np    = train_ds.labels.numpy()
    class_counts = np.bincount(labels_np)
    cw = torch.tensor(
        len(labels_np) / (NUM_CLASSES * class_counts.astype(float)),
        dtype=torch.float).to(DEVICE)

    model     = BiLSTMClassifier(INPUT_DIM, HIDDEN_SIZE, NUM_LAYERS,
                                  DROPOUT, NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"  Device: {DEVICE} | train={len(train_ds)}")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = correct = total = 0
        for x, y in make_loader(train_ds, train=True):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(-1) == y).sum().item()
            total      += len(y)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"loss={total_loss/total:.4f} | "
                  f"train_acc={correct/total*100:.1f}%")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    parser.add_argument("--mock",   action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.mock:
        print("[MOCK] Generating random data")
        train_ds, _, test_idx = make_mock_data()
    else:
        print(f"[REAL] Loading {args.data}")
        train_ds, _, test_idx = load_data(args.data)

    model = train_model(train_ds, args.epochs)

    torch.save({
        "state_dict":  model.state_dict(),
        "num_classes": NUM_CLASSES,
        "input_dim":   INPUT_DIM,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
        "test_idx":    test_idx,
        "data_path":   args.data,
    }, CKPT_PATH)
    print(f"\nCheckpoint saved → {CKPT_PATH}")


if __name__ == "__main__":
    main()