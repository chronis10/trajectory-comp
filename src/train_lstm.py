"""
train_lstm.py — Bidirectional LSTM baseline for fishing vessel trajectory classification.

Architecture:
  Input: (B, 512, 5) — full trajectory, 5 features
  BiLSTM (2 layers, hidden=128, dropout=0.3)
  Final hidden state (concat fwd+bwd) → Linear → binary logit

Usage:
  python train_lstm.py                  # single run, real data
  python train_lstm.py --mock           # quick smoke-test with random tensors
  python train_lstm.py --runs 5         # average over 5 runs
  python train_lstm.py --epochs 50      # override epochs
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import f1_score, confusion_matrix

# ─── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE  = 16
EPOCHS      = 100
LR          = 1e-4
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
SEQ_LEN     = 512
INPUT_DIM   = 5
NUM_CLASSES = 2
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Paths ────────────────────────────────────────────────────────────────────
SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SRC_DIR)
DATA_PATH  = os.path.join(ROOT_DIR, "data", "processed", "trajectories.pkl")
CKPT_PATH  = os.path.join(ROOT_DIR, "trained", "lstm.pth")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
JSON_OUT   = os.path.join(ASSETS_DIR, "lstm_results.json")
PNG_OUT    = os.path.join(ASSETS_DIR, "lstm_confusion_matrix.png")


# ─── Model ────────────────────────────────────────────────────────────────────
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS, dropout=DROPOUT, num_classes=NUM_CLASSES):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # concat of fwd + bwd final hidden → 2 * hidden_size
        self.classifier = nn.Linear(2 * hidden_size, num_classes)

    def forward(self, x):
        # x: (B, T, input_dim)
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * 2, B, hidden_size)
        # take last layer: forward = h_n[-2], backward = h_n[-1]
        h_fwd = h_n[-2]          # (B, hidden_size)
        h_bwd = h_n[-1]          # (B, hidden_size)
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, 2*hidden_size)
        h_cat = self.dropout(h_cat)
        return self.classifier(h_cat)              # (B, num_classes)


# ─── Dataset Wrapper ──────────────────────────────────────────────────────────
class TrajDataset(Dataset):
    """Wraps raw (N, 512, 5) array + labels with per-trajectory normalisation."""

    def __init__(self, trajectories: np.ndarray, labels: np.ndarray):
        assert trajectories.shape[1:] == (SEQ_LEN, INPUT_DIM), \
            f"Expected (N,512,5), got {trajectories.shape}"
        self.labels = torch.tensor(labels, dtype=torch.long)
        # Normalise per trajectory per feature: subtract mean, divide by std
        trajs = trajectories.astype(np.float32)
        mean = trajs.mean(axis=1, keepdims=True)          # (N,1,5)
        std  = trajs.std(axis=1, keepdims=True) + 1e-8    # (N,1,5)
        self.features = torch.tensor((trajs - mean) / std, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ─── Data Loading ─────────────────────────────────────────────────────────────
def load_real_data():
    """Load FishingTrajectoryDataset and return train/test TrajDataset pairs."""
    sys.path.insert(0, SRC_DIR)
    from traj_gen import FishingTrajectoryDataset

    ds = FishingTrajectoryDataset(DATA_PATH)
    train_idx, test_idx = ds.split_by_traj_id(test_frac=0.2, seed=42)

    trajs   = np.array(ds.trajectories)   # (N, 512, 5)
    labels  = np.array(ds.traj_labels)    # (N,)

    train_ds = TrajDataset(trajs[train_idx], labels[train_idx])
    test_ds  = TrajDataset(trajs[test_idx],  labels[test_idx])
    return train_ds, test_ds


def make_mock_data(n=123, seed=0):
    """Return TrajDataset objects built from random tensors (smoke-test only)."""
    rng = np.random.default_rng(seed)
    trajs  = rng.standard_normal((n, SEQ_LEN, INPUT_DIM)).astype(np.float32)
    labels = rng.integers(0, 2, size=n).astype(np.int64)

    n_train = int(0.8 * n)
    idx     = rng.permutation(n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    train_ds = TrajDataset(trajs[train_idx], labels[train_idx])
    test_ds  = TrajDataset(trajs[test_idx],  labels[test_idx])
    return train_ds, test_ds


def make_loader(ds: TrajDataset, train=True) -> DataLoader:
    sampler = None
    if train:
        labels_np = ds.labels.numpy()
        class_counts  = np.bincount(labels_np)
        class_weights = 1.0 / class_counts.astype(float)
        sample_weights = class_weights[labels_np]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.float),
            num_samples=len(ds),
            replacement=True,
        )
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=(sampler is None and train),
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )


# ─── Training ─────────────────────────────────────────────────────────────────
def train_one_run(train_ds: TrajDataset, test_ds: TrajDataset, epochs: int, seed: int = 0):
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Class weights for CrossEntropy
    labels_np     = train_ds.labels.numpy()
    class_counts  = np.bincount(labels_np)
    cw            = torch.tensor(
        len(labels_np) / (NUM_CLASSES * class_counts.astype(float)),
        dtype=torch.float,
    ).to(DEVICE)

    model     = BiLSTMClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_loader = make_loader(train_ds, train=True)

    print(f"  Training on {DEVICE} | train={len(train_ds)} test={len(test_ds)}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            preds       = logits.argmax(dim=-1)
            correct    += (preds == y).sum().item()
            total      += len(y)

        if epoch % 10 == 0:
            avg_loss = total_loss / total
            acc      = correct / total * 100
            print(f"  Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} | train_acc={acc:.1f}%")

    return model


# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(model: nn.Module, test_ds: TrajDataset):
    model.eval()
    loader = make_loader(test_ds, train=False)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            preds  = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.numpy().tolist())

    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    cm  = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    # Normalise rows (true-class recall)
    row_sums = cm.sum(axis=1, keepdims=True).astype(float)
    row_sums[row_sums == 0] = 1.0
    cm_norm = (cm / row_sums).tolist()
    return float(f1), cm_norm


# ─── Serialisation ────────────────────────────────────────────────────────────
LABEL_NAMES = ["sailing", "fishing"]


def build_result_json(f1: float, cm_norm: list) -> dict:
    return {
        "f1_macro": round(f1, 6),
        "label_names": LABEL_NAMES,
        "confusion_matrix": {
            "rows": LABEL_NAMES,
            "cols": LABEL_NAMES,
            "values": cm_norm,
        },
    }


def build_avg_result_json(f1_list: list, cm_list: list, n_runs: int) -> dict:
    f1_arr = np.array(f1_list)
    cm_arr = np.array(cm_list)           # (runs, 2, 2)
    cm_mean = cm_arr.mean(axis=0).tolist()
    return {
        "n_runs": n_runs,
        "label_names": LABEL_NAMES,
        "f1_mean":    float(round(f1_arr.mean(), 6)),
        "f1_std":     float(round(f1_arr.std(), 6)),
        "f1_min":     float(round(f1_arr.min(), 6)),
        "f1_max":     float(round(f1_arr.max(), 6)),
        "f1_per_run": [float(round(v, 6)) for v in f1_list],
        "confusion_matrix_mean": {
            "rows": LABEL_NAMES,
            "cols": LABEL_NAMES,
            "values": [[round(v, 4) for v in row] for row in cm_mean],
        },
    }


def save_confusion_matrix_png(cm_norm: list, path: str, title: str = "LSTM Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
        xlabel="Predicted", ylabel="True",
        title=title,
    )
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_norm[i][j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_norm[i][j] > 0.5 else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train BiLSTM fishing classifier")
    parser.add_argument("--mock",   action="store_true", help="Use random mock data")
    parser.add_argument("--runs",   type=int, default=1, help="Number of runs to average")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs per run")
    args = parser.parse_args()

    os.makedirs(ASSETS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)

    # ── Load data ──
    if args.mock:
        print("[MOCK] Generating random data (123 trajectories, shape 512×5)")
        get_data = lambda seed: make_mock_data(seed=seed)
    else:
        print(f"[REAL] Loading from {DATA_PATH}")
        _real = load_real_data()          # load once, reuse across runs
        get_data = lambda seed: _real

    f1_list, cm_list = [], []

    for run in range(args.runs):
        print(f"\n── Run {run + 1}/{args.runs} ──────────────────────────────")
        train_ds, test_ds = get_data(seed=run)
        model = train_one_run(train_ds, test_ds, epochs=args.epochs, seed=run)
        f1, cm_norm = evaluate(model, test_ds)
        print(f"  → macro F1 = {f1:.4f}")
        f1_list.append(f1)
        cm_list.append(cm_norm)

    # ── Save checkpoint (last run) ──
    torch.save({
        "state_dict": model.state_dict(),
        "num_classes": NUM_CLASSES,
        "input_dim":   INPUT_DIM,
        "hidden_size": HIDDEN_SIZE,
        "num_layers":  NUM_LAYERS,
    }, CKPT_PATH)
    print(f"\nCheckpoint saved → {CKPT_PATH}")

    # ── Single-run outputs (last run, for traj_clas.py compatibility) ──
    result = build_result_json(f1_list[-1], cm_list[-1])
    with open(JSON_OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results JSON  → {JSON_OUT}")
    save_confusion_matrix_png(cm_list[-1], PNG_OUT)

    # ── Multi-run average outputs (for compare_results.py) ──
    avg_json_path = os.path.join(ASSETS_DIR, "lstm_avg.json")
    avg_png_path  = os.path.join(ASSETS_DIR, "lstm_avg_confusion_matrix.png")

    avg_result = build_avg_result_json(f1_list, cm_list, args.runs)
    with open(avg_json_path, "w") as f:
        json.dump(avg_result, f, indent=2)
    print(f"Avg JSON      → {avg_json_path}")

    save_confusion_matrix_png(
        avg_result["confusion_matrix_mean"]["values"],
        avg_png_path,
        title=f"LSTM Confusion Matrix (avg over {args.runs} runs)",
    )

    # ── Summary ──
    print("\n══ Final Results ══════════════════════════════════")
    if args.runs == 1:
        print(f"  F1 macro : {f1_list[0]:.4f}")
    else:
        print(f"  F1 macro : {avg_result['f1_mean']:.4f} ± {avg_result['f1_std']:.4f}")
        print(f"  F1 range : [{avg_result['f1_min']:.4f}, {avg_result['f1_max']:.4f}]")
    print("═══════════════════════════════════════════════════")


if __name__ == "__main__":
    main()