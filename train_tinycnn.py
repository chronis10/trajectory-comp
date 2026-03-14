"""
train_tinycnn.py — TinyCNN baseline for AIS trajectory classification
======================================================================
Two modes, selectable via --mode:
  raw  : TinyCNN on raw (T, 5) normalized features
  vq   : TinyCNN on VQ codebook indices (T,) extracted from a frozen VQ-VAE

This is a paper baseline — deliberately simple, no VQ-VAE architecture used.

Usage
-----
python train_tinycnn.py --pkl trajectories.pkl --mode raw --epochs 50
python train_tinycnn.py --pkl trajectories.pkl --mode vq  --epochs 50 --pth vqvae.pth
"""

import argparse
import glob
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler, random_split


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Model definitions ──────────────────────────────────────────────────────────

class TinyCNN_Raw(nn.Module):
    """
    TinyCNN operating on raw (B, T, 5) normalized feature sequences.

    Architecture (per spec):
        Conv1d(5, 32, k=7, p=3) + ReLU + MaxPool(4)   → (B, 32, T/4)
        Conv1d(32, 64, k=5, p=2) + ReLU + MaxPool(4)  → (B, 64, T/16)
        Conv1d(64, 128, k=3, p=1) + ReLU + MaxPool(4) → (B, 128, T/64)
        AdaptiveAvgPool1d(1)                            → (B, 128, 1)
        Flatten → Linear(128, 64) + ReLU + Dropout(0.3) → Linear(64, C)
    """
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(5,   32,  kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32,  64,  kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64,  128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (B, T, 5) → transpose to (B, 5, T) for Conv1d
        x = x.transpose(1, 2)
        x = self.convs(x)
        return self.head(x)


class TinyCNN_VQ(nn.Module):
    """
    TinyCNN operating on VQ codebook indices (B, T) as integers.

    The embedding table is learned from scratch — it is NOT the VQ-VAE codebook.
    The VQ-VAE is only used to extract code indices; its weights are frozen and
    discarded after that step.

    Architecture (per spec):
        Embedding(num_embeddings, 32)              → (B, T, 32)
        transpose to (B, 32, T)
        Conv1d(32, 64, k=7, p=3) + ReLU + MaxPool(4)   → (B, 64,  T/4)
        Conv1d(64, 128, k=5, p=2) + ReLU + MaxPool(4)  → (B, 128, T/16)
        Conv1d(128, 128, k=3, p=1) + ReLU + MaxPool(4) → (B, 128, T/64)
        AdaptiveAvgPool1d(1) → Flatten
        Linear(128, 64) + ReLU + Dropout(0.3) → Linear(64, C)
    """
    def __init__(self, num_embeddings: int, num_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, 32)
        self.convs = nn.Sequential(
            nn.Conv1d(32,  64,  kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64,  128, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (B, T) int → embed → (B, T, 32) → (B, 32, T)
        x = self.embedding(x).transpose(1, 2)
        x = self.convs(x)
        return self.head(x)


# ── VQ code extraction ─────────────────────────────────────────────────────────

def load_vqvae(pth_path: str, device):
    """Load a saved VQ-VAE checkpoint. Returns (model, args_dict, num_embeddings)."""
    sys.path.insert(0, ".")
    from _model_def import VQVAE

    ckpt  = torch.load(pth_path, map_location="cpu", weights_only=False)
    args  = ckpt["args"]
    model = VQVAE(
        in_channels=5,
        embedding_dim=args["embedding_dim"],
        num_embeddings=args["num_embeddings"],
        num_classes=ckpt["num_classes"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    # Freeze every parameter — we never update the VQ-VAE
    for p in model.parameters():
        p.requires_grad_(False)
    return model, args


@torch.no_grad()
def extract_vq_codes(vqvae, X_tensor: torch.Tensor, device, batch: int = 32) -> torch.Tensor:
    """
    Run X through the frozen VQ-VAE encoder and return the nearest codebook
    index for every timestep.

    Parameters
    ----------
    vqvae     : frozen VQVAE instance
    X_tensor  : (N, T, 5) float32
    Returns   : (N, T) int64 — one codebook index per timestep
    """
    all_codes = []
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb = xb.to(device)

        # Replicate the exact VQ lookup used in VQVAE.forward / encode()
        anchor = xb[:, 0:1, :2]
        x_rel  = xb.clone()
        x_rel[:, :, :2] = xb[:, :, :2] - anchor

        z_e   = vqvae.encoder(x_rel)          # (B, T, D)
        z_e   = vqvae.pre_vq_ln(z_e)          # layer norm

        flat_z = z_e.reshape(-1, z_e.size(-1))
        dist = (
            flat_z.pow(2).sum(1, keepdim=True)
            + vqvae.vq.embedding.pow(2).sum(1)
            - 2 * flat_z @ vqvae.vq.embedding.t()
        )
        idx = dist.argmin(1).view(xb.size(0), xb.size(1))  # (B, T)
        all_codes.append(idx.cpu())

    return torch.cat(all_codes, dim=0)   # (N, T) int64


# ── Dataset helpers ────────────────────────────────────────────────────────────

def make_weighted_sampler(y_train: np.ndarray) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that gives each class equal expected
    representation per batch — same logic as the VQ-VAE training script.
    """
    classes, counts = np.unique(y_train, return_counts=True)
    class_weights   = 1.0 / counts                          # inverse frequency
    sample_weights  = class_weights[y_train]                # per-sample weight
    sampler = WeightedRandomSampler(
        weights     = torch.tensor(sample_weights, dtype=torch.float),
        num_samples = len(sample_weights),
        replacement = True,
    )
    return sampler


def find_latest_checkpoint(directory: str = ".") -> str | None:
    candidates = glob.glob(os.path.join(directory, "vqvae*.pth"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


# ── Training loop ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss   = F.cross_entropy(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        correct    += (logits.argmax(1) == yb).sum().item()
        total      += len(yb)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss   = F.cross_entropy(logits, yb)
        total_loss += loss.item()
        correct    += (logits.argmax(1) == yb).sum().item()
        total      += len(yb)
    return total_loss / len(loader), correct / total


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TinyCNN baseline classifier for AIS trajectories"
    )
    parser.add_argument("--pkl",    default="trajectories.pkl",
                        help="Path to trajectories.pkl")
    parser.add_argument("--mode",   choices=["raw", "vq"], required=True,
                        help="raw = train on (T,5) features; vq = train on VQ codes (T,)")
    parser.add_argument("--pth",    default=None,
                        help="VQ-VAE checkpoint path (required for --mode vq)")
    parser.add_argument("--epochs", type=int,   default=50)
    parser.add_argument("--batch",  type=int,   default=64)
    parser.add_argument("--lr",     type=float, default=1e-3)
    parser.add_argument("--seed",   type=int,   default=42)
    parser.add_argument("--out",    default=None,
                        help="Output checkpoint path (auto-named if not set)")
    args = parser.parse_args()

    # ── validate args
    if args.mode == "vq" and args.pth is None:
        args.pth = find_latest_checkpoint(".")
        if args.pth is None:
            parser.error("--mode vq requires --pth (no vqvae*.pth found automatically)")
        print(f"Auto-selected VQ-VAE checkpoint: {args.pth}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Mode   : {args.mode}")

    # ── load dataset
    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X_raw     = torch.tensor(data["X"], dtype=torch.float32)   # (N, T, 5)
    y_all     = np.array(data["y"])                             # (N,)
    labels    = data["labels"]
    num_classes = len(labels)
    N, T, _  = X_raw.shape
    print(f"Dataset: {N} windows, T={T}, classes={labels}")

    # ── train/val split — same seed=42 generator as VQ-VAE script
    val_len = max(1, int(N * 0.2))
    trn_len = N - val_len
    g       = torch.Generator().manual_seed(args.seed)

    if args.mode == "raw":
        # ── MODE: raw features (T, 5)
        y_tensor = torch.tensor(y_all, dtype=torch.long)
        full_ds  = TensorDataset(X_raw, y_tensor)
        trn_ds, val_ds = random_split(full_ds, [trn_len, val_len], generator=g)

        # WeightedRandomSampler on training indices only
        trn_indices = trn_ds.indices
        y_train     = y_all[trn_indices]
        sampler     = make_weighted_sampler(y_train)

        trn_loader = DataLoader(trn_ds, batch_size=args.batch, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

        model = TinyCNN_Raw(num_classes=num_classes).to(device)

    else:
        # ── MODE: VQ codes (T,)
        print(f"\nLoading VQ-VAE from: {args.pth}")
        vqvae, vq_args = load_vqvae(args.pth, device)
        num_embeddings  = vq_args["num_embeddings"]
        print(f"VQ-VAE loaded — num_embeddings={num_embeddings}  (VQ-VAE is frozen)")

        print("Extracting VQ codes …")
        codes   = extract_vq_codes(vqvae, X_raw, device, batch=args.batch)  # (N, T) int
        del vqvae  # free memory — we're done with it
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        y_tensor = torch.tensor(y_all, dtype=torch.long)
        full_ds  = TensorDataset(codes, y_tensor)
        trn_ds, val_ds = random_split(full_ds, [trn_len, val_len], generator=g)

        trn_indices = trn_ds.indices
        y_train     = y_all[trn_indices]
        sampler     = make_weighted_sampler(y_train)

        trn_loader = DataLoader(trn_ds, batch_size=args.batch, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

        model = TinyCNN_VQ(num_embeddings=num_embeddings, num_classes=num_classes).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ── training
    best_val_acc  = 0.0
    best_epoch    = 0
    best_state    = None

    for epoch in range(1, args.epochs + 1):
        trn_loss, trn_acc = train_one_epoch(model, trn_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{args.epochs}  "
                  f"trn_loss={trn_loss:.4f}  trn_acc={trn_acc*100:.1f}%  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc*100:.1f}%"
                  + (" ★" if epoch == best_epoch else ""))

    # ── save best checkpoint
    if args.out is None:
        ts      = datetime.now().strftime("%m%d_%H%M")
        args.out = f"tinycnn_{args.mode}_ep{args.epochs}_{ts}.pth"

    torch.save({
        "mode":        args.mode,
        "model_state": best_state,
        "best_val_acc": best_val_acc,
        "best_epoch":   best_epoch,
        "args":         vars(args),
        "labels":       labels,
    }, args.out)
    print(f"\nBest checkpoint saved → {args.out}")

    # ── final summary (paper table row)
    print("\n=== RESULTS ===")
    print(f"Mode        : {args.mode}")
    print(f"Val Accuracy: {best_val_acc*100:.2f}%")
    print(f"Best epoch  : {best_epoch}")
    print(f"Params      : {n_params:,}")


if __name__ == "__main__":
    main()