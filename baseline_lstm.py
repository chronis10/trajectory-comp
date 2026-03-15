"""
baseline_lstm.py — BiGRU sequence classifier baseline
======================================================

Design decisions
----------------
Features  : All 5 normalised features [lat, lon, speed, heading, turn_rate],
            with lat/lon zero-meaned per trajectory (same as VQ-VAE encoder).
            Absolute position leaks geographic region → the model would learn
            "fishing happens near Denmark" rather than "this motion is fishing".
            Zero-meaning forces it to learn from shape + kinematics only.

Model     : 2-layer bidirectional GRU → mean-pool → FC head.
            BiGRU because fishing loops look the same forwards and backwards;
            a unidirectional model would treat clockwise ≠ anticlockwise.

Imbalance : WeightedRandomSampler only (no weighted loss).
            The sampler already balances batches — adding weighted CE on top
            double-corrects and makes loss values hard to interpret.

Metrics   : Accuracy + per-class recall printed every epoch.
            With 94.6% fishing, accuracy alone cannot reveal majority collapse.
            Recall for sailing (minority) is the key diagnostic number.

Training  : Segment-level split (no leakage), cosine-annealing LR,
            same seed as VQ-VAE → directly comparable val numbers.

Usage
-----
python baseline_lstm.py --pkl trajectories_fixed.pkl
python baseline_lstm.py --pkl trajectories_fixed.pkl --fast   # ~5 min
"""

import argparse
import os
import pickle
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def segment_split(seg_ids, val_split: float, seed: int):
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val    = max(1, int(len(unique_segs) * val_split))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    trn_mask = ~val_mask
    print(f"Segment split: {len(unique_segs)} segments → "
          f"{len(unique_segs)-n_val} train, {n_val} val")
    print(f"  Windows: {trn_mask.sum()} train, {val_mask.sum()} val")
    return np.where(trn_mask)[0], np.where(val_mask)[0]


def subsample_by_segment(X, y, seg_ids, frac, num_classes, seed):
    rng = np.random.default_rng(seed)
    unique_segs = np.unique(seg_ids)
    rng.shuffle(unique_segs)
    n_keep    = max(num_classes, int(len(unique_segs) * frac))
    keep_segs = set(unique_segs[:n_keep])
    mask      = np.array([s in keep_segs for s in seg_ids])
    return X[mask], y[mask], seg_ids[mask]


def zero_mean_coords(X: torch.Tensor) -> torch.Tensor:
    """
    Zero-mean lat/lon per trajectory (cols 0,1), leave cols 2-4 unchanged.
    Matches the VQ-VAE encoder's x_rel computation exactly.
    X : (N, T, 5)
    """
    X = X.clone()
    anchor = X[:, 0:1, :2]        # (N, 1, 2)
    X[:, :, :2] = X[:, :, :2] - anchor
    return X


# ---------------------------------------------------------------------------
# Model — 2-layer BiGRU
# ---------------------------------------------------------------------------

class BiGRUClassifier(nn.Module):
    """
    Input  : (B, T, 5)  zero-meaned lat/lon + speed + heading + turn_rate
    Output : (B, num_classes)
    """
    def __init__(self, in_channels=5, hidden_dim=128,
                 num_layers=2, num_classes=2, dropout=0.3):
        super().__init__()

        # Linear projection before GRU — helps when feature scales differ
        self.in_proj = nn.Linear(in_channels, hidden_dim)

        self.gru = nn.GRU(
            input_size    = hidden_dim,
            hidden_size   = hidden_dim,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = dropout if num_layers > 1 else 0.0,
        )

        # 2*hidden because bidirectional
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        x      = self.in_proj(x)          # (B, T, H)
        out, _ = self.gru(x)              # (B, T, 2H)
        pooled = out.mean(dim=1)          # (B, 2H)  — mean pooling over time
        return self.head(pooled)          # (B, C)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Per-class recall
# ---------------------------------------------------------------------------

def per_class_recall(all_preds, all_labels, num_classes):
    """Returns list of recall per class (TP / (TP+FN)), -1 if no samples."""
    recalls = []
    for c in range(num_classes):
        mask = (all_labels == c)
        if mask.sum() == 0:
            recalls.append(-1.0)
        else:
            recalls.append((all_preds[mask] == c).mean())
    return recalls


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimiser, device, is_train):
    model.train(is_train)
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            # Unweighted CE — sampler already balances classes
            loss   = F.cross_entropy(logits, y_batch)

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            total_loss += loss.item()
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(y_batch.cpu())

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    acc        = (all_preds == all_labels).mean()
    loss_avg   = total_loss / len(loader)
    return loss_avg, acc, all_preds, all_labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",        default="trajectories_fixed.pkl")
    parser.add_argument("--epochs",     type=int,   default=60)
    parser.add_argument("--batch",      type=int,   default=64)
    parser.add_argument("--hidden_dim", type=int,   default=128)
    parser.add_argument("--num_layers", type=int,   default=2)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--val_split",  type=float, default=0.2)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--out",        default=None)
    parser.add_argument("--fast",       action="store_true",
                        help="20%% segments, 20 epochs (~5 min)")
    args = parser.parse_args()

    if args.fast:
        args.epochs = 20
        print("*** FAST MODE: 20 epochs, 20%% of segments ***")

    if args.out is None:
        ts       = datetime.now().strftime("%m%d_%H%M")
        args.out = f"lstm_h{args.hidden_dim}_ep{args.epochs}_{ts}.pth"
    print(f"Output → {args.out}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── load data ─────────────────────────────────────────────────────────
    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"], dtype=torch.float32)   # (N, T, 5)
    y       = torch.tensor(data["y"], dtype=torch.long)
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))
    labels  = data["labels"]
    num_classes = len(labels)

    # Zero-mean lat/lon per trajectory — same as VQ-VAE, prevents geo leakage
    X = zero_mean_coords(X)

    print(f"Dataset  : {len(X)} windows  shape={tuple(X.shape)}  classes={labels}")
    counts = np.bincount(y.numpy(), minlength=num_classes)
    print(f"Class dist : { {labels[i]: int(c) for i,c in enumerate(counts)} }")
    majority_acc = counts.max() / counts.sum()
    print(f"Majority-class baseline: {majority_acc*100:.2f}%  "
          f"(always predict '{labels[counts.argmax()]}')")

    if args.fast:
        X_np, y_np, seg_ids = subsample_by_segment(
            X.numpy(), y.numpy(), seg_ids, 0.20, num_classes, args.seed)
        X = torch.tensor(X_np, dtype=torch.float32)
        y = torch.tensor(y_np, dtype=torch.long)

    trn_idx, val_idx = segment_split(seg_ids, args.val_split, args.seed)

    # WeightedRandomSampler — balances batches without touching the loss
    trn_labels = y[trn_idx].numpy()
    trn_counts = np.bincount(trn_labels, minlength=num_classes)
    sw         = torch.tensor([1.0 / max(trn_counts[yi], 1)
                                for yi in trn_labels])
    sampler    = WeightedRandomSampler(sw, num_samples=len(trn_idx),
                                       replacement=True)

    trn_loader = DataLoader(TensorDataset(X[trn_idx], y[trn_idx]),
                            batch_size=args.batch, sampler=sampler)
    val_loader = DataLoader(TensorDataset(X[val_idx], y[val_idx]),
                            batch_size=args.batch, shuffle=False)

    # ── model ─────────────────────────────────────────────────────────────
    model = BiGRUClassifier(
        in_channels = X.shape[-1],
        hidden_dim  = args.hidden_dim,
        num_layers  = args.num_layers,
        num_classes = num_classes,
        dropout     = args.dropout,
    ).to(device)
    print(f"\nBiGRU params : {model.n_params():,}")
    print(f"Features     : all 5 (lat/lon zero-meaned, speed, heading, turn_rate)")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-5)

    best_val_acc = -1.0
    history      = []

    # Header — recall columns named per class
    recall_hdr = "  ".join(f"R({labels[c][:4]})" for c in range(num_classes))
    print(f"\n{'Ep':>4}  {'TrnLoss':>8}  {'TrnAcc':>7}  "
          f"{'ValLoss':>8}  {'ValAcc':>7}  {recall_hdr}")
    print("-" * (48 + 10 * num_classes))

    for epoch in range(1, args.epochs + 1):
        trn_loss, trn_acc, _, _          = run_epoch(model, trn_loader,
                                                      optimiser, device,
                                                      is_train=True)
        val_loss, val_acc, vp, vl        = run_epoch(model, val_loader,
                                                      None, device,
                                                      is_train=False)
        scheduler.step()

        recalls    = per_class_recall(vp, vl, num_classes)
        recall_str = "  ".join(f"{r*100:>7.2f}%" for r in recalls)
        marker     = " ←" if val_acc > best_val_acc else ""

        print(f"{epoch:>4d}  {trn_loss:>8.5f}  {trn_acc*100:>6.2f}%  "
              f"{val_loss:>8.5f}  {val_acc*100:>6.2f}%  {recall_str}{marker}")

        history.append(dict(epoch=epoch,
                            trn_loss=trn_loss, trn_acc=trn_acc,
                            val_loss=val_loss, val_acc=val_acc,
                            val_recalls=recalls))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(dict(
                model_state  = model.state_dict(),
                args         = vars(args),
                class_names  = labels,
                num_classes  = num_classes,
                history      = history,
                best_val_acc = best_val_acc,
            ), args.out)

    print(f"\nBest val acc : {best_val_acc*100:.2f}%")
    print(f"Saved        → {args.out}")


if __name__ == "__main__":
    main()