"""
train_vqvae.py
==============
Train the VQ-VAE on normalised AIS trajectory windows.

All hyperparameters are read from config/default.yaml by default.
Any value can be overridden on the command line.

Loss
----
    x_rel       = x[:, :, :2] - x[:, 0:1, :2]          relative positions
    delta_tgt   = diff(x_rel, dim=1)                     true step vectors  (B, T-1, 2)
    delta_recon = diff(recon_rel, dim=1)                 recon step vectors (B, T-1, 2)

    recon_loss  = MSE(recon_rel, x_rel)
                  Penalises absolute position error in relative coordinates.

    dir_loss    = mean(1 − cos_sim(Δrecon / |Δrecon|, [cos θ, sin θ]))
                  Cosine distance between the reconstructed step direction
                  and the observed vessel heading.  Scale-invariant — does
                  not collapse to zero on near-stationary segments.

    length_loss = MSE(Σ|Δrecon|, Σ|Δtgt|)
                  Penalises trajectories that are too short or too long.
                  Sums (not means) over timesteps to produce a large early
                  signal (≈25 at epoch 1) that forces the decoder to get
                  scale right before the finer losses take over.

    vq_loss     = commitment_cost * MSE(z_e, z_q^stop-grad)
                  Moves the encoder outputs toward the codebook; the codebook
                  itself is updated by EMA and has no gradient here.

    cls_loss    = cross_entropy(logits, y, weight=inverse_freq)
                  Introduced with a linear warmup (epochs 15→40 by default)
                  to let the codebook stabilise before classification gradients
                  can push it to encode class identity over trajectory shape.

    total = recon_loss
          + λ_phys   * dir_loss
          + λ_length * length_loss
          + vq_loss
          + β(epoch) * cls_loss

Checkpoints
-----------
Written to out/models/ with a self-describing filename:
    vqvae_ep120_d128_k512_lp1.0_ll0.5_b0.05_MMDD_HHMM.pth

Usage
-----
    # Full run from config:
    python train_vqvae.py

    # Quick 15-epoch smoke test on 20% of segments:
    python train_vqvae.py --fast

    # Override specific knobs without editing the config:
    python train_vqvae.py --epochs 60 --lr 3e-4 --embedding_dim 64

    # Custom experiment config:
    python train_vqvae.py --config config/ablation.yaml
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# Allow running from the project root without installing the package
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src._model_def import VQVAE
from src.config import (
    add_config_arg, ensure_output_dirs, load_config, merge_cli,
    resolve_device, vqvae_checkpoint_name,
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
# Classification loss warmup schedule
# =============================================================================

def get_beta(epoch: int, beta_max: float, warmup_start: int, warmup_end: int) -> float:
    """
    Linear warmup for the classification loss weight β.

    Holds β = 0 for epochs ≤ warmup_start to let the codebook build a
    geometry around trajectory shape before the classifier can push it
    toward class-discriminative features.  Ramps linearly to beta_max
    between warmup_start and warmup_end, then stays constant.
    """
    if epoch <= warmup_start:
        return 0.0
    if epoch >= warmup_end:
        return beta_max
    return beta_max * (epoch - warmup_start) / max(warmup_end - warmup_start, 1)


# =============================================================================
# Segment-level train/val split
# =============================================================================

def segment_split(
    X: torch.Tensor,
    y: torch.Tensor,
    seg_ids: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Hold out val_frac of unique segments for validation.

    Split is at the segment level so no window from a held-out segment
    leaks into training.  Adjacent windows share 256 timesteps; a random
    window-level split would leak heavily correlated data.

    Returns train_indices, val_indices as index arrays into X / y.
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
# Subsample by segment (for fast / normal_speed presets)
# =============================================================================

def subsample_by_segment(
    X: torch.Tensor,
    y: torch.Tensor,
    seg_ids: np.ndarray,
    frac: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Keep a random fraction of segments (whole segments, not individual windows).

    Used by the --fast and --normal_speed presets to reduce wall-clock time
    without breaking the segment-level split invariant.
    """
    rng = np.random.default_rng(seed)
    unique_segs = np.unique(seg_ids)
    rng.shuffle(unique_segs)
    n_keep    = max(1, int(len(unique_segs) * frac))
    keep_segs = set(unique_segs[:n_keep])
    keep_idx  = np.where(np.array([s in keep_segs for s in seg_ids]))[0]
    return X[keep_idx], y[keep_idx], seg_ids[keep_idx]


# =============================================================================
# Per-component gradient norm logging
# =============================================================================

def grad_stats(model: nn.Module) -> dict[str, float]:
    """
    Compute L2 gradient norm per named sub-module.

    Returns a dict like {"encoder": 0.12, "decoder": 0.08, ...}.
    Useful for diagnosing gradient imbalance between the reconstruction
    and classification branches.
    """
    groups: dict[str, list[float]] = {
        "encoder": [], "vq": [], "decoder": [], "classifier": [], "other": []
    }
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        norm = p.grad.data.norm(2).item()
        matched = False
        for key in ["encoder", "vq", "decoder", "classifier"]:
            if name.startswith(key) or f".{key}" in name:
                groups[key].append(norm)
                matched = True
                break
        if not matched:
            groups["other"].append(norm)
    return {k: sum(x ** 2 for x in v) ** 0.5 for k, v in groups.items() if v}


# =============================================================================
# Loss computation
# =============================================================================

def compute_losses(
    model:         VQVAE,
    X_batch:       torch.Tensor,
    y_batch:       torch.Tensor,
    class_weights: torch.Tensor,
    beta:          float,
    lambda_phys:   float,
    lambda_length: float,
    feat_min:      torch.Tensor,
    feat_max:      torch.Tensor,
) -> dict:
    """
    Single forward pass through the VQ-VAE and all loss terms.

    Parameters
    ----------
    feat_min, feat_max : (5,) tensors on CPU
        Used to de-normalise the heading channel for the direction loss.
        The heading channel (index 3) is stored normalised; we need radians
        to compute [cos θ, sin θ].

    Returns a dict with keys:
        total, recon, dir, length, vq, cls, pp, logits
    """
    recon_rel, recon_abs, z_q, vq_loss, logits, pp = model(X_batch)

    anchor = X_batch[:, 0:1, :2]
    x_rel  = X_batch[:, :, :2] - anchor           # (B, T, 2)

    # Position reconstruction: the core VQ-VAE objective
    recon_loss = F.mse_loss(recon_rel, x_rel)

    # Step vectors for direction and length losses
    delta_tgt   = x_rel[:, 1:, :]    - x_rel[:, :-1, :]       # (B, T-1, 2)
    delta_recon = recon_rel[:, 1:, :] - recon_rel[:, :-1, :]   # (B, T-1, 2)

    # Direction loss: cosine distance between reconstructed steps and heading
    # De-normalise heading from [0,1] back to radians
    heading_norm = X_batch[:, :-1, 3]                          # (B, T-1)
    h_min = float(feat_min[3])
    h_max = float(feat_max[3])
    heading_rad  = heading_norm * (h_max - h_min) + h_min      # radians

    expected_dir = torch.stack(
        [torch.cos(heading_rad), torch.sin(heading_rad)], dim=-1
    )                                                           # (B, T-1, 2)

    # Normalise reconstructed step directions (eps prevents NaN for zero steps)
    delta_dir = F.normalize(delta_recon, dim=-1, eps=1e-6)     # (B, T-1, 2)

    cos_sim  = (delta_dir * expected_dir).sum(dim=-1)          # (B, T-1)
    dir_loss = (1.0 - cos_sim).mean()

    # Length loss: MSE of total arc length (sum over steps, not mean).
    # Large early signal (~25 at epoch 1) forces the decoder to match scale
    # before the finer direction and position losses dominate.
    recon_lengths = torch.norm(delta_recon, dim=-1).sum(dim=1)  # (B,)
    orig_lengths  = torch.norm(delta_tgt,   dim=-1).sum(dim=1)  # (B,)
    length_loss   = F.mse_loss(recon_lengths, orig_lengths)

    # Classification loss with inverse-frequency class weights
    cls_loss = F.cross_entropy(logits, y_batch, weight=class_weights)

    total = (
        recon_loss
        + lambda_phys   * dir_loss
        + lambda_length * length_loss
        + vq_loss
        + beta          * cls_loss
    )

    return dict(
        total=total, recon=recon_loss, dir=dir_loss,
        length=length_loss, vq=vq_loss, cls=cls_loss,
        pp=pp, logits=logits,
    )


# =============================================================================
# Training and evaluation loops
# =============================================================================

def train_epoch(
    model:         VQVAE,
    loader:        DataLoader,
    optimiser:     torch.optim.Optimizer,
    device:        torch.device,
    beta:          float,
    lambda_phys:   float,
    lambda_length: float,
    class_weights: torch.Tensor,
    feat_min:      torch.Tensor,
    feat_max:      torch.Tensor,
    grad_clip:     float  = 1.0,
    debug_grads:   bool   = False,
) -> tuple[dict[str, float], float]:
    model.train()
    sums = {k: 0.0 for k in ["total", "recon", "dir", "length", "vq", "cls", "pp"]}
    correct = total = n_batches = 0
    epoch_grad_norm  = 0.0
    epoch_grad_stats: dict[str, float] = {}

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        losses = compute_losses(
            model, X_batch, y_batch, class_weights,
            beta, lambda_phys, lambda_length,
            feat_min, feat_max,
        )

        optimiser.zero_grad()
        losses["total"].backward()

        batch_norm = sum(
            p.grad.data.norm(2).item() ** 2
            for p in model.parameters() if p.grad is not None
        ) ** 0.5
        epoch_grad_norm += batch_norm

        if debug_grads:
            stats = grad_stats(model)
            for k, v in stats.items():
                epoch_grad_stats[k] = epoch_grad_stats.get(k, 0.0) + v

        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimiser.step()

        for k in sums:
            v = losses[k]
            sums[k] += v.item() if hasattr(v, "item") else float(v)
        correct  += (losses["logits"].argmax(1) == y_batch).sum().item()
        total    += len(y_batch)
        n_batches += 1

    avg_norm = epoch_grad_norm / n_batches
    if debug_grads:
        avg_stats = {k: v / n_batches for k, v in epoch_grad_stats.items() if v > 0}
        parts = [f"{k}={v:.4f}" for k, v in avg_stats.items()]
        print(f"  grad_norm: {avg_norm:.4f}  |  " + "  ".join(parts))
    else:
        print(f"  grad_norm: {avg_norm:.4f}")

    n = len(loader)
    return {k: sums[k] / n for k in sums}, correct / total


@torch.no_grad()
def eval_epoch(
    model:         VQVAE,
    loader:        DataLoader,
    device:        torch.device,
    beta:          float,
    lambda_phys:   float,
    lambda_length: float,
    class_weights: torch.Tensor,
    feat_min:      torch.Tensor,
    feat_max:      torch.Tensor,
) -> tuple[dict[str, float], float]:
    model.eval()
    sums = {k: 0.0 for k in ["total", "recon", "dir", "length", "vq", "cls", "pp"]}
    correct = total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        losses = compute_losses(
            model, X_batch, y_batch, class_weights,
            beta, lambda_phys, lambda_length,
            feat_min, feat_max,
        )
        for k in sums:
            v = losses[k]
            sums[k] += v.item() if hasattr(v, "item") else float(v)
        correct += (losses["logits"].argmax(1) == y_batch).sum().item()
        total   += len(y_batch)

    n = len(loader)
    return {k: sums[k] / n for k in sums}, correct / total


# =============================================================================
# Codebook diagnostics
# =============================================================================

@torch.no_grad()
def codebook_diagnostic(
    model:          VQVAE,
    loader:         DataLoader,
    device:         torch.device,
    num_embeddings: int,
) -> None:
    """
    Print codebook utilisation and z_q variance.

    Unique active codes: how many distinct codebook entries were assigned
    across the entire validation set.  Near num_embeddings = healthy;
    near 1 = codebook collapse.

    z_q_var: variance of the mean-pooled quantised vectors across the batch.
    Very low variance (<1e-4) suggests all trajectories are mapping to the
    same few codes regardless of content.
    """
    model.eval()
    all_indices, z_q_means = [], []

    for (X_batch,) in loader:
        X_batch = X_batch.to(device)
        anchor  = X_batch[:, 0:1, :2]
        x_rel   = X_batch.clone()
        x_rel[:, :, :2] = X_batch[:, :, :2] - anchor

        z_e    = model.encoder(x_rel)
        z_e    = model.pre_vq_ln(z_e)
        flat_z = z_e.reshape(-1, z_e.size(-1))
        dist   = (
            flat_z.pow(2).sum(1, keepdim=True)
            + model.vq.embedding.pow(2).sum(1)
            - 2 * flat_z @ model.vq.embedding.t()
        )
        idx = dist.argmin(1)
        all_indices.append(idx.cpu())
        z_q = model.vq.embedding[idx].view(X_batch.size(0), X_batch.size(1), -1)
        z_q_means.append(z_q.mean(dim=1).cpu())

    all_indices  = torch.cat(all_indices)
    unique_codes = all_indices.unique().numel()
    z_q_means    = torch.cat(z_q_means, dim=0)
    z_q_var      = z_q_means.var(dim=0).mean().item()

    status = "COLLAPSE" if z_q_var < 1e-4 else "OK"
    print(
        f"  [codebook] unique={unique_codes}/{num_embeddings}"
        f"  ({100 * unique_codes / num_embeddings:.1f}%)"
        f"  z_q_var={z_q_var:.6f}  ({status})"
    )


# =============================================================================
# Per-epoch reconstruction visualisation
# =============================================================================

@torch.no_grad()
def epoch_reconstruction(
    model:     VQVAE,
    X_all:     torch.Tensor,
    y_all:     torch.Tensor,
    labels:    list[str],
    feat_min:  list[float],
    feat_max:  list[float],
    epoch:     int,
    base_dir:  str,
    n_samples: int = 20,
    batch:     int = 32,
    device:    str = "cpu",
) -> None:
    """
    Save n_samples side-by-side original / reconstruction plots for one epoch.

    Each panel is independently centred on its own bounding box so the
    trajectory always fills the frame.  Written to:
        {base_dir}/epoch-{epoch:03d}/{i:04d}.png
    """
    out_dir = os.path.join(base_dir, f"epoch-{epoch:03d}")
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    n_total = len(X_all)
    indices = np.linspace(0, n_total - 1, n_samples, dtype=int)
    sel_X   = X_all[indices].to(device)

    recons = []
    for i in range(0, len(sel_X), batch):
        xb = sel_X[i:i + batch]
        _, recon_abs, *_ = model(xb)
        recons.append(recon_abs.cpu().numpy())
    recons = np.concatenate(recons, axis=0)

    fm = np.array(feat_min)[:2]
    fs = np.array(feat_max)[:2]
    orig_abs  = X_all[indices, :, :2].numpy() * (fs - fm) + fm
    recon_deg = recons * (fs - fm) + fm

    def panel_limits(data, pad_frac=0.2, min_span=1e-4):
        lat_min, lat_max = data[:, 0].min(), data[:, 0].max()
        lon_min, lon_max = data[:, 1].min(), data[:, 1].max()
        span = max(lat_max - lat_min, lon_max - lon_min, min_span) * (1 + pad_frac)
        clat = (lat_max + lat_min) / 2
        clon = (lon_max + lon_min) / 2
        return (clon - span / 2, clon + span / 2), (clat - span / 2, clat + span / 2)

    for step, (orig, rec, idx) in enumerate(zip(orig_abs, recon_deg, indices), 1):
        label_str = labels[int(y_all[idx])]
        mse       = float(np.mean((orig - rec) ** 2))

        orig_xlim, orig_ylim = panel_limits(orig)
        rec_xlim,  rec_ylim  = panel_limits(rec)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, data, color, title, xlim, ylim in [
            (axes[0], orig, "steelblue",   f"Original  [{label_str}]", orig_xlim, orig_ylim),
            (axes[1], rec,  "forestgreen", f"Recon  MSE={mse:.5f}",    rec_xlim,  rec_ylim),
        ]:
            ax.plot(data[:, 1], data[:, 0], "-o", color=color, markersize=2, linewidth=1)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Lon", fontsize=7)
            ax.set_ylabel("Lat", fontsize=7)
            ax.tick_params(labelsize=6)
        plt.suptitle(f"Epoch {epoch}", fontsize=8, y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{step:04d}.png"), dpi=100, bbox_inches="tight")
        plt.close()

    mean_mse = np.mean((orig_abs - recon_deg) ** 2)
    print(f"  [recon] epoch {epoch} → {out_dir}/  (mean MSE {mean_mse:.5f})")


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AIS trajectory VQ-VAE"
    )
    add_config_arg(parser)

    # Every argument below maps to a config key.
    # Passing it on the CLI overrides the config value for this run only.
    parser.add_argument("--pkl",              default=None)
    parser.add_argument("--out",              default=None,   help="Override checkpoint path")
    parser.add_argument("--epochs",           type=int,   default=None)
    parser.add_argument("--batch",            type=int,   default=None)
    parser.add_argument("--embedding_dim",    type=int,   default=None)
    parser.add_argument("--num_embeddings",   type=int,   default=None)
    parser.add_argument("--hidden_channels",  type=int,   default=None)
    parser.add_argument("--lr",               type=float, default=None)
    parser.add_argument("--beta_max",         type=float, default=None)
    parser.add_argument("--lambda_phys",      type=float, default=None)
    parser.add_argument("--lambda_length",    type=float, default=None)
    parser.add_argument("--cls_warmup_start", type=int,   default=None)
    parser.add_argument("--cls_warmup_end",   type=int,   default=None)
    parser.add_argument("--dead_threshold",   type=float, default=None)
    parser.add_argument("--val_split",        type=float, default=None)
    parser.add_argument("--seed",             type=int,   default=None)
    parser.add_argument("--debug_grads",      action="store_true")
    parser.add_argument("--diag_every",       type=int,   default=None)
    parser.add_argument("--fast",        action="store_true",
                        help="20%% segments, 15 epochs (~5 min)")
    parser.add_argument("--normal_speed", action="store_true",
                            help="50%% segments, 40 epochs (~15 min)")
    parser.add_argument("--ablation",     action="store_true",
                            help="Save final epoch instead of best val_acc. Use with --beta_max 0.0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)

    # Merge CLI overrides into the config tree
    cfg = merge_cli(cfg, {
        "paths.pkl":                   args.pkl,
        "training.epochs":             args.epochs,
        "training.batch_size":         args.batch,
        "model.embedding_dim":         args.embedding_dim,
        "model.num_embeddings":        args.num_embeddings,
        "model.hidden_channels":       args.hidden_channels,
        "training.lr":                 args.lr,
        "training.beta_max":           args.beta_max,
        "training.lambda_phys":        args.lambda_phys,
        "training.lambda_length":      args.lambda_length,
        "training.cls_warmup_start":   args.cls_warmup_start,
        "training.cls_warmup_end":     args.cls_warmup_end,
        "model.dead_threshold":        args.dead_threshold,
        "split.val_frac":              args.val_split,
        "split.seed":                  args.seed,
        "diagnostics.diag_every":      args.diag_every,
    })

    # Presets override epochs and segment fraction
    seg_frac = None
    if args.fast:
        cfg.training.epochs  = cfg.training.fast.epochs
        cfg.diagnostics.diag_every = cfg.training.fast.diag_every
        seg_frac = cfg.training.fast.seg_frac
        print(f"*** FAST MODE: {cfg.training.epochs} epochs, {seg_frac*100:.0f}% segments ***")
    elif args.normal_speed:
        cfg.training.epochs  = cfg.training.normal_speed.epochs
        cfg.diagnostics.diag_every = cfg.training.normal_speed.diag_every
        seg_frac = cfg.training.normal_speed.seg_frac
        print(f"*** NORMAL SPEED: {cfg.training.epochs} epochs, {seg_frac*100:.0f}% segments ***")

    pkl_path = args.pkl or cfg.paths.pkl
    out_path = args.out  or vqvae_checkpoint_name(cfg, tag="vqvae")
    print(f"Checkpoint → {out_path}")

    set_seed(cfg.split.seed)
    device = torch.device(resolve_device(cfg.misc.device))
    print(f"Device     : {device}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X           = torch.tensor(data["X"],  dtype=torch.float32)
    y           = torch.tensor(data["y"],  dtype=torch.long)
    seg_ids     = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))
    class_names = data["labels"]
    num_classes = len(class_names)
    feat_min    = torch.tensor(data["feat_min"], dtype=torch.float32)
    feat_max    = torch.tensor(data["feat_max"], dtype=torch.float32)

    if seg_frac is not None:
        X, y, seg_ids = subsample_by_segment(X, y, seg_ids, seg_frac, cfg.split.seed)
        print(f"Using {len(X)} windows after subsampling")

    print(
        f"Dataset  : {len(X)} windows  shape={tuple(X.shape)}  classes={class_names}"
    )
    class_counts = np.bincount(y.numpy(), minlength=num_classes)
    print(f"Class dist: { {class_names[i]: int(c) for i, c in enumerate(class_counts)} }")

    # Inverse-frequency class weights for cross-entropy
    cw = torch.tensor([1.0 / max(c, 1) for c in class_counts], dtype=torch.float32)
    cw = (cw / cw.sum() * num_classes).to(device)
    print(f"Cls weights: { {class_names[i]: round(float(w), 3) for i, w in enumerate(cw.cpu())} }")
    print(f"\nCoord        : RELATIVE (per-window zero-mean at first point)")
    print(f"Direction λ  : {cfg.training.lambda_phys}")
    print(f"Length λ     : {cfg.training.lambda_length}")
    print(
        f"β warmup     : 0 → ep{cfg.training.cls_warmup_start}, "
        f"ramp to {cfg.training.beta_max} by ep{cfg.training.cls_warmup_end}"
    )

    trn_idx, val_idx = segment_split(
        X, y, seg_ids, cfg.split.val_frac, cfg.split.seed
    )

    # WeightedRandomSampler upsamples the minority class during training
    trn_labels     = y[trn_idx].numpy()
    trn_counts     = np.bincount(trn_labels, minlength=num_classes)
    sample_weights = torch.tensor([1.0 / max(trn_counts[yi], 1) for yi in trn_labels])
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(trn_idx), replacement=True
    )

    trn_ds = TensorDataset(X[trn_idx], y[trn_idx])
    val_ds = TensorDataset(X[val_idx], y[val_idx])

    trn_loader   = DataLoader(trn_ds, batch_size=cfg.training.batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False)
    val_x_loader = DataLoader(
        TensorDataset(X[val_idx]), batch_size=cfg.training.batch_size, shuffle=False
    )

    model = VQVAE(
        in_channels     = cfg.model.in_channels,
        embedding_dim   = cfg.model.embedding_dim,
        num_embeddings  = cfg.model.num_embeddings,
        hidden_channels = cfg.model.hidden_channels,
        num_classes     = num_classes,
        commitment_cost = cfg.model.commitment_cost,
        dead_threshold  = cfg.model.dead_threshold,
        encoder_type    = cfg.model.encoder_type,
        decoder_type    = cfg.model.decoder_type,
        quantizer_type  = cfg.model.quantizer_type,
        decoder_kwargs  = vars(cfg.model.decoder_gru),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nVQ-VAE params: {n_params:,}")

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=cfg.training.epochs, eta_min=cfg.training.lr_min
    )

    best_val_acc = -1.0
    history      = []

    from datetime import datetime
    recon_base = os.path.join(
        cfg.paths.recon_images_dir,
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_live",
    )
    os.makedirs(recon_base, exist_ok=True)
    print(f"Recon images → {recon_base}/epoch-NNN/\n")

    print(
        f"{'Ep':>4} {'Beta':>6} {'Loss':>8} {'Recon':>7} "
        f"{'Dir':>7} {'Len':>7} {'VQ':>6} {'Cls':>7} "
        f"{'PP':>6} {'TrnAcc':>7} {'ValAcc':>7}"
    )
    print("-" * 96)

    for epoch in range(1, cfg.training.epochs + 1):
        beta = get_beta(
            epoch, cfg.training.beta_max,
            cfg.training.cls_warmup_start, cfg.training.cls_warmup_end,
        )
        print(f"Epoch {epoch}/{cfg.training.epochs}  beta={beta:.4f}")

        trn, trn_acc = train_epoch(
            model, trn_loader, optimiser, device,
            beta, cfg.training.lambda_phys, cfg.training.lambda_length,
            cw, feat_min, feat_max,
            grad_clip=cfg.training.grad_clip,
            debug_grads=args.debug_grads,
        )
        val, val_acc = eval_epoch(
            model, val_loader, device,
            beta, cfg.training.lambda_phys, cfg.training.lambda_length,
            cw, feat_min, feat_max,
        )
        scheduler.step()

        print(
            f"{epoch:>4d} {beta:>6.4f} {trn['total']:>8.5f} "
            f"{trn['recon']:>7.5f} {trn['dir']:>7.5f} "
            f"{trn['length']:>7.5f} {trn['vq']:>6.4f} "
            f"{trn['cls']:>7.4f} {trn['pp']:>6.1f} "
            f"{trn_acc*100:>6.2f}% {val_acc*100:>6.2f}%"
        )

        diag_every = cfg.diagnostics.diag_every
        if diag_every > 0 and epoch % diag_every == 0:
            codebook_diagnostic(model, val_x_loader, device, cfg.model.num_embeddings)

        if epoch % cfg.diagnostics.recon_every == 0:
            epoch_reconstruction(
                model, X, y, class_names,
                feat_min.tolist(), feat_max.tolist(),
                epoch, recon_base,
                n_samples=cfg.diagnostics.recon_n_samples,
                batch=cfg.training.batch_size,
                device=device,
            )

        history.append({
            "epoch": epoch, "beta": beta,
            **{f"trn_{k}": v for k, v in trn.items()},
            "trn_acc": trn_acc,
            **{f"val_{k}": v for k, v in val.items()},
            "val_acc": val_acc,
        })

        # Save best checkpoint (only after classification warmup ends)
        save_cond = (
            epoch == cfg.training.epochs
            if args.ablation
            else val_acc >= best_val_acc and epoch >= cfg.training.cls_warmup_end
        )
        if save_cond:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args":        vars(cfg),
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "history":     history,
                    "feat_min":    feat_min.tolist(),
                    "feat_max":    feat_max.tolist(),
                },
                out_path,
            )

    size_kb = os.path.getsize(out_path) // 1024 if os.path.exists(out_path) else 0
    print(f"\nBest val acc : {best_val_acc * 100:.2f}%")
    print(f"Saved → {out_path}  ({size_kb} KB)")


if __name__ == "__main__":
    main()