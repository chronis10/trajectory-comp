"""
baseline_bigru.py
=================
Bidirectional GRU classifier for AIS trajectory classification.

Trained and evaluated on the same normalised windows and segment-level
split as the VQ-VAE.  Serves as a strong sequence-model baseline: it sees
the full 5-feature normalised signal and cannot reconstruct the trajectory.

Architecture
------------
    in_proj  : Linear(5 → hidden_dim)
    BiGRU    : num_layers bidirectional GRU layers
    mean-pool: average over the time dimension
    head     : LayerNorm → Dropout → Linear → GELU → Dropout → Linear(num_classes)

The input coordinates are zero-meaned per window (subtract the first
timestep's lat/lon) to remove geographic location and force the model to
classify from motion shape — the same normalisation applied in the VQ-VAE
encoder.

Usage
-----
    python baseline_bigru.py

    # Override specific knobs:
    python baseline_bigru.py --epochs 40 --hidden_dim 256

    # Custom config:
    python baseline_bigru.py --config config/ablation.yaml
"""

from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent))

from src.config import (
    add_config_arg, baseline_checkpoint_name, ensure_output_dirs,
    load_config, merge_cli, resolve_device,
)


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Train / val split
# =============================================================================

def segment_split(
    seg_ids:  np.ndarray,
    val_frac: float,
    seed:     int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Segment-level split: hold out val_frac of unique segments entirely.

    Identical to the split used in train_vqvae.py so results are comparable.
    """
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val    = max(1, int(len(unique_segs) * val_frac))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    print(
        f"Segment split: {len(unique_segs)} segments → "
        f"{len(unique_segs) - n_val} train, {n_val} val"
    )
    print(f"  Windows: {(~val_mask).sum()} train, {val_mask.sum()} val")
    return np.where(~val_mask)[0], np.where(val_mask)[0]


# =============================================================================
# Input preprocessing
# =============================================================================

def zero_mean_coords(X: torch.Tensor) -> torch.Tensor:
    """
    Subtract each window's first lat/lon from all timesteps in that window.

    This removes geographic location from the input so the model must
    classify from motion shape alone — consistent with the VQ-VAE encoder
    which applies the same transformation (called "coordinate decoupling"
    in the paper).
    """
    X = X.clone()
    X[:, :, :2] = X[:, :, :2] - X[:, 0:1, :2]
    return X


# =============================================================================
# Metrics
# =============================================================================

def print_metrics(
    preds:       np.ndarray,
    labels_arr:  np.ndarray,
    class_names: list[str],
) -> None:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(preds, labels_arr):
        cm[l, p] += 1

    print("\nPer-class metrics:")
    f1s = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        f1s.append(f1)
        print(
            f"  {name:>10}  acc={tp / max(cm[i, :].sum(), 1) * 100:.2f}%  "
            f"prec={prec*100:.2f}%  recall={rec*100:.2f}%  "
            f"F1={f1*100:.2f}%  n={cm[i, :].sum()}"
        )
    print(f"\nMacro F1   : {np.mean(f1s)*100:.2f}%")
    print(
        f"Weighted F1: "
        f"{sum(f1s[i] * cm[i, :].sum() for i in range(num_classes)) / len(labels_arr) * 100:.2f}%"
    )
    print(f"Overall acc: {(preds == labels_arr).mean() * 100:.2f}%")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print("         " + "  ".join(f"{n:>10}" for n in class_names))
    for i, name in enumerate(class_names):
        print(f"{name:>8} " + "  ".join(f"{cm[i, j]:>10d}" for j in range(num_classes)))


# =============================================================================
# Model
# =============================================================================

class BiGRUClassifier(nn.Module):
    """
    Two-layer bidirectional GRU classifier for fixed-length trajectory windows.

    The bidirectional architecture reads the sequence both forward and
    backward, so the representation at each timestep integrates context
    from the full window.  The mean-pool aggregation then summarises the
    whole sequence into a single vector for classification.
    """

    def __init__(
        self,
        in_channels: int   = 5,
        hidden_dim:  int   = 128,
        num_layers:  int   = 2,
        num_classes: int   = 2,
        dropout:     float = 0.3,
    ):
        super().__init__()
        # Project input features to hidden_dim before the GRU so the first
        # recurrent layer does not have to perform both feature mixing and
        # temporal integration at the same time
        self.in_proj = nn.Linear(in_channels, hidden_dim)
        self.gru = nn.GRU(
            input_size  = hidden_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0,
        )
        # 2*hidden_dim because bidirectional doubles the output width
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)        # (B, T, hidden_dim)
        out, _ = self.gru(x)       # (B, T, 2*hidden_dim)
        return self.head(out.mean(dim=1))  # (B, num_classes)


# =============================================================================
# Training / eval loop
# =============================================================================

def run_epoch(
    model:     BiGRUClassifier,
    loader:    DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device:    torch.device,
    is_train:  bool,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.train(is_train)
    total_loss = 0.0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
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
    return (
        total_loss / len(loader),
        (all_preds == all_labels).mean(),
        all_preds,
        all_labels,
    )


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the BiGRU baseline classifier"
    )
    add_config_arg(parser)
    parser.add_argument("--pkl",        default=None)
    parser.add_argument("--out",        default=None, help="Override checkpoint path")
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--batch",      type=int,   default=None)
    parser.add_argument("--hidden_dim", type=int,   default=None)
    parser.add_argument("--num_layers", type=int,   default=None)
    parser.add_argument("--dropout",    type=float, default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--val_split",  type=float, default=None)
    parser.add_argument("--seed",       type=int,   default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)

    bcfg = cfg.baselines.bigru
    cfg  = merge_cli(cfg, {
        "baselines.bigru.epochs":     args.epochs,
        "baselines.bigru.batch_size": args.batch,
        "baselines.bigru.hidden_dim": args.hidden_dim,
        "baselines.bigru.num_layers": args.num_layers,
        "baselines.bigru.dropout":    args.dropout,
        "baselines.bigru.lr":         args.lr,
        "split.val_frac":             args.val_split,
        "split.seed":                 args.seed,
    })
    # Re-bind after merge
    bcfg = cfg.baselines.bigru

    out_path = args.out or baseline_checkpoint_name(cfg, "bigru")

    set_seed(cfg.split.seed)
    device = torch.device(resolve_device(cfg.misc.device))
    print(f"Output → {out_path}\nDevice : {device}")

    pkl_path = args.pkl or cfg.paths.pkl
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X = zero_mean_coords(torch.tensor(data["X"], dtype=torch.float32))
    y = torch.tensor(data["y"], dtype=torch.long)
    seg_ids     = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))
    class_names = data["labels"]
    num_classes = len(class_names)

    print(f"Dataset: {len(X)} windows  classes={class_names}")
    counts = np.bincount(y.numpy(), minlength=num_classes)
    print(f"Class dist: { {class_names[i]: int(c) for i, c in enumerate(counts)} }")

    trn_idx, val_idx = segment_split(seg_ids, cfg.split.val_frac, cfg.split.seed)

    trn_labels = y[trn_idx].numpy()
    trn_counts = np.bincount(trn_labels, minlength=num_classes)
    sw         = torch.tensor([1.0 / max(trn_counts[yi], 1) for yi in trn_labels])
    sampler    = WeightedRandomSampler(sw, num_samples=len(trn_idx), replacement=True)

    trn_loader = DataLoader(
        TensorDataset(X[trn_idx], y[trn_idx]),
        batch_size=bcfg.batch_size, sampler=sampler,
    )
    val_loader = DataLoader(
        TensorDataset(X[val_idx], y[val_idx]),
        batch_size=bcfg.batch_size, shuffle=False,
    )

    model = BiGRUClassifier(
        in_channels = X.shape[-1],
        hidden_dim  = bcfg.hidden_dim,
        num_layers  = bcfg.num_layers,
        num_classes = num_classes,
        dropout     = bcfg.dropout,
    ).to(device)
    print(f"BiGRU params: {sum(p.numel() for p in model.parameters()):,}")

    optimiser = torch.optim.Adam(
        model.parameters(), lr=bcfg.lr, weight_decay=bcfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=bcfg.epochs, eta_min=1e-5
    )

    best_val_acc = -1.0
    best_state   = None
    best_preds   = None
    best_labels  = None

    print(f"\n{'Ep':>4}  {'TrnLoss':>8}  {'TrnAcc':>7}  {'ValLoss':>8}  {'ValAcc':>7}")
    print("-" * 48)

    for epoch in range(1, bcfg.epochs + 1):
        trn_loss, trn_acc, _, _ = run_epoch(model, trn_loader, optimiser, device, True)
        val_loss, val_acc, vp, vl = run_epoch(model, val_loader, None, device, False)
        scheduler.step()
        marker = " ←" if val_acc > best_val_acc else ""
        print(
            f"{epoch:>4d}  {trn_loss:>8.5f}  {trn_acc*100:>6.2f}%  "
            f"{val_loss:>8.5f}  {val_acc*100:>6.2f}%{marker}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds   = vp.copy()
            best_labels  = vl.copy()

    print(f"\nBest val acc: {best_val_acc*100:.2f}%")
    print_metrics(best_preds, best_labels, class_names)

    torch.save(
        dict(
            model_state   = best_state,
            args          = vars(bcfg),
            class_names   = class_names,
            num_classes   = num_classes,
            best_val_acc  = best_val_acc,
        ),
        out_path,
    )
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()