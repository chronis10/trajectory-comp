"""
train_vqvae.py — VQ-VAE training with direction + length losses
===============================================================

Changes from previous version:
  1. Segment-level train/val split using seg_ids from pkl (no leakage).
     Falls back to window-level split if seg_ids not present.

  2. Direction consistency loss replaces the collapsed phys_loss.
     Penalises reconstructed step directions that deviate from the
     vessel's observed heading. Scale-invariant — will not collapse.

  3. Length loss: penalises the decoder for producing a trajectory
     whose total path length differs from the original. Fixes GRU drift.

  4. lambda_delta removed (was always zero after epoch 5).
     lambda_phys now controls the direction loss weight.
     lambda_length controls the length loss weight (new arg).

Loss
----
  x_rel        = x[:,:,:2] - x[:,0:1,:2]          relative positions
  delta_tgt    = diff(x_rel, dim=1)               true deltas  (B,T-1,2)
  delta_recon  = diff(recon_rel, dim=1)           recon deltas (B,T-1,2)

  recon_loss   = MSE(recon_rel, x_rel)

  dir_loss     = mean(1 - cos_sim(delta_recon_dir, heading_dir))
                 where heading_dir = [cos(heading_rad), sin(heading_rad)]
                 This is scale-invariant and never collapses to zero.

  length_loss  = MSE(sum|delta_recon|, sum|delta_tgt|)
                 Penalises trajectory that is too short or too long.

  vq_loss      = EMA commitment loss
  cls_loss     = cross_entropy(logits, y, weight=cw)

  total = recon_loss
        + lambda_phys   * dir_loss
        + lambda_length * length_loss
        + vq_loss
        + beta(epoch)   * cls_loss

Usage
-----
# quick sanity check (~5 min)
python train_vqvae.py --pkl trajectories_fixed.pkl --fast

# medium check (~15 min)  ← run this first
python train_vqvae.py --pkl trajectories_fixed.pkl --normal_speed \\
       --beta_max 0.05 --lambda_phys 1.0 --lambda_length 0.5

# full training (~45 min)
python train_vqvae.py --pkl trajectories_fixed.pkl --epochs 120 \\
       --beta_max 0.05 --lambda_phys 1.0 --lambda_length 0.5 \\
       --cls_warmup_start 15 --cls_warmup_end 40 --dead_threshold 0.5
"""

import argparse
import os
import pickle
import random

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (DataLoader, TensorDataset,
                               WeightedRandomSampler)

from _model_def import VQVAE


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_beta(epoch: int, beta_max: float,
             warmup_start: int, warmup_end: int) -> float:
    if epoch <= warmup_start:
        return 0.0
    if epoch >= warmup_end:
        return beta_max
    return beta_max * (epoch - warmup_start) / max(warmup_end - warmup_start, 1)


def segment_split(X, y, seg_ids, val_split, seed):
    """
    Hold out val_split fraction of unique segments entirely.
    No window from a val segment appears in train.
    Returns trn_indices, val_indices as numpy arrays.
    """
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val = max(1, int(len(unique_segs) * val_split))
    val_segs = set(unique_segs[:n_val])

    val_mask = np.array([s in val_segs for s in seg_ids])
    trn_mask = ~val_mask

    print(f"Segment split: {len(unique_segs)} segments → "
          f"{(~val_mask[:len(unique_segs)]).sum() if False else len(unique_segs)-n_val} train, "
          f"{n_val} val segments")
    print(f"  Windows: {trn_mask.sum()} train, {val_mask.sum()} val")

    return np.where(trn_mask)[0], np.where(val_mask)[0]


def grad_stats(model):
    groups = {"encoder": [], "vq": [], "decoder": [],
              "classifier": [], "other": []}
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
    return {k: sum(x**2 for x in v)**0.5 for k, v in groups.items() if v}


def compute_losses(model, X_batch, y_batch, class_weights,
                   beta, lambda_phys, lambda_length,
                   feat_min, feat_max):
    """
    Forward pass + all losses.

    feat_min, feat_max : 1-D tensors on CPU, shape (5,)
                         used to denormalise heading for direction loss.
    """
    recon_rel, recon_abs, z_q, vq_loss, logits, pp = model(X_batch)

    anchor    = X_batch[:, 0:1, :2]
    x_rel     = X_batch[:, :, :2] - anchor             # (B, T, 2)

    # ── position reconstruction ──────────────────────────────────────────────
    recon_loss = F.mse_loss(recon_rel, x_rel)

    # ── step deltas ──────────────────────────────────────────────────────────
    delta_tgt   = x_rel[:, 1:, :]   - x_rel[:, :-1, :]          # (B, T-1, 2)
    delta_recon = recon_rel[:, 1:, :] - recon_rel[:, :-1, :]     # (B, T-1, 2)

    # ── direction consistency loss ───────────────────────────────────────────
    # Use departure heading: x[:, :-1, 3]  (not arrival)
    heading_norm = X_batch[:, :-1, 3]                             # (B, T-1)
    h_min = float(feat_min[3])
    h_max = float(feat_max[3])
    heading_rad  = heading_norm * (h_max - h_min) + h_min         # radians

    # expected direction unit vector from heading
    expected_dir = torch.stack([
        torch.cos(heading_rad),
        torch.sin(heading_rad),
    ], dim=-1)                                                     # (B, T-1, 2)

    # actual direction of reconstructed deltas — normalise safely
    delta_dir = F.normalize(delta_recon, dim=-1, eps=1e-6)        # (B, T-1, 2)

    # cosine similarity: 1 = perfect, 0 = perpendicular, -1 = opposite
    cos_sim  = (delta_dir * expected_dir).sum(dim=-1)             # (B, T-1)
    dir_loss = (1.0 - cos_sim).mean()

    # ── length loss ──────────────────────────────────────────────────────────
    # penalise trajectories that are too short or too long
    recon_lengths = torch.norm(delta_recon, dim=-1).sum(dim=1)    # (B,)
    orig_lengths  = torch.norm(delta_tgt,   dim=-1).sum(dim=1)    # (B,)
    length_loss   = F.mse_loss(recon_lengths, orig_lengths)

    # ── classification ───────────────────────────────────────────────────────
    cls_loss = F.cross_entropy(logits, y_batch, weight=class_weights)

    total = (recon_loss
             + lambda_phys   * dir_loss
             + lambda_length * length_loss
             + vq_loss
             + beta * cls_loss)

    return dict(
        total=total, recon=recon_loss, dir=dir_loss,
        length=length_loss, vq=vq_loss, cls=cls_loss, pp=pp,
        logits=logits,
    )


def train_epoch(model, loader, optimiser, device,
                beta, lambda_phys, lambda_length, class_weights,
                feat_min, feat_max, debug_grads=False):
    model.train()
    sums = {k: 0.0 for k in
            ["total", "recon", "dir", "length", "vq", "cls", "pp"]}
    correct = total = n_batches = 0
    epoch_grad_norm  = 0.0
    epoch_grad_stats = {}

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        losses = compute_losses(model, X_batch, y_batch, class_weights,
                                beta, lambda_phys, lambda_length,
                                feat_min, feat_max)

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

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()

        for k in sums:
            v = losses[k]
            sums[k] += v.item() if hasattr(v, "item") else float(v)
        correct += (losses["logits"].argmax(1) == y_batch).sum().item()
        total   += len(y_batch)
        n_batches += 1

    n = len(loader)
    avg_norm = epoch_grad_norm / n_batches
    if debug_grads:
        avg_stats = {k: v / n_batches for k, v in epoch_grad_stats.items()
                     if v > 0}
        parts = [f"{k}={v:.4f}" for k, v in avg_stats.items()]
        print(f"  grad_norm: {avg_norm:.4f}  |  " + "  ".join(parts))
    else:
        print(f"  grad_norm: {avg_norm:.4f}")

    return {k: sums[k]/n for k in sums}, correct/total


@torch.no_grad()
def eval_epoch(model, loader, device,
               beta, lambda_phys, lambda_length, class_weights,
               feat_min, feat_max):
    model.eval()
    sums = {k: 0.0 for k in
            ["total", "recon", "dir", "length", "vq", "cls", "pp"]}
    correct = total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        losses = compute_losses(model, X_batch, y_batch, class_weights,
                                beta, lambda_phys, lambda_length,
                                feat_min, feat_max)
        for k in sums:
            v = losses[k]
            sums[k] += v.item() if hasattr(v, "item") else float(v)
        correct += (losses["logits"].argmax(1) == y_batch).sum().item()
        total   += len(y_batch)

    n = len(loader)
    return {k: sums[k]/n for k in sums}, correct/total


@torch.no_grad()
def codebook_diagnostic(model, loader, device, num_embeddings):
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
    print(f"  [codebook] unique={unique_codes}/{num_embeddings} "
          f"({100*unique_codes/num_embeddings:.1f}%)  "
          f"z_q_var={z_q_var:.6f} "
          f"({'COLLAPSE' if z_q_var < 1e-4 else 'OK'})")


@torch.no_grad()
def epoch_reconstruction(model, X_all, y_all, labels, feat_min, feat_max,
                          epoch, base_dir, n_samples=20, batch=32, device="cpu"):
    out_dir = os.path.join(base_dir, f"epoch-{epoch:03d}")
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    n_total  = len(X_all)
    indices  = np.linspace(0, n_total - 1, n_samples, dtype=int)

    sel_X = X_all[indices].to(device)
    recons = []
    for i in range(0, len(sel_X), batch):
        xb = sel_X[i:i+batch]
        _, recon_abs, *_ = model(xb)
        recons.append(recon_abs.cpu().numpy())
    recons = np.concatenate(recons, axis=0)

    fm = np.array(feat_min)[:2]
    fs = np.array(feat_max)[:2]
    orig_abs  = X_all[indices, :, :2].numpy() * (fs - fm) + fm
    recon_deg = recons * (fs - fm) + fm

    for step, (orig, rec, idx) in enumerate(zip(orig_abs, recon_deg, indices), 1):
        label_str = labels[int(y_all[idx])]
        mse       = float(np.mean((orig - rec) ** 2))

        # ── shared axis limits: cover both original and reconstruction ──────
        # Per-panel limits: each plot is centred on its own data
        def panel_limits(data, other=None, pad_frac=0.2, min_span=1e-4):
            """Square axis limits centred on `data`, with optional padding
            large enough to also show `other` if it is nearby."""
            all_pts = np.concatenate([data, other], axis=0) if other is not None else data
            lat_min, lat_max = all_pts[:, 0].min(), all_pts[:, 0].max()
            lon_min, lon_max = all_pts[:, 1].min(), all_pts[:, 1].max()
            lat_span = max(lat_max - lat_min, min_span)
            lon_span = max(lon_max - lon_min, min_span)
            span  = max(lat_span, lon_span) * (1 + pad_frac)
            clat  = (lat_max + lat_min) / 2
            clon  = (lon_max + lon_min) / 2
            ylim  = (clat - span / 2, clat + span / 2)
            xlim  = (clon - span / 2, clon + span / 2)
            return xlim, ylim

        orig_xlim, orig_ylim = panel_limits(orig)
        rec_xlim,  rec_ylim  = panel_limits(rec)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, data, color, title, xlim, ylim in [
            (axes[0], orig, "steelblue",   f"Original  [{label_str}]", orig_xlim, orig_ylim),
            (axes[1], rec,  "forestgreen", f"Recon  MSE={mse:.5f}",    rec_xlim,  rec_ylim),
        ]:
            ax.plot(data[:, 1], data[:, 0], "-o", color=color,
                    markersize=2, linewidth=1)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Lon", fontsize=7); ax.set_ylabel("Lat", fontsize=7)
            ax.tick_params(labelsize=6)
        plt.suptitle(f"Epoch {epoch}", fontsize=8, y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{step:04d}.png"),
                    dpi=100, bbox_inches="tight")
        plt.close()

    print(f"  [recon] epoch {epoch} → {out_dir}/  "
          f"(mean MSE {np.mean((orig_abs - recon_deg)**2):.5f})")


def subsample_by_segment(X, y, seg_ids, frac, num_classes, seed):
    """Subsample keeping segment integrity — whole segments in or out."""
    rng = np.random.default_rng(seed)
    unique_segs = np.unique(seg_ids)
    rng.shuffle(unique_segs)
    n_keep = max(1, int(len(unique_segs) * frac))
    keep_segs = set(unique_segs[:n_keep])
    keep_mask = np.array([s in keep_segs for s in seg_ids])
    keep_idx  = np.where(keep_mask)[0]
    return X[keep_idx], y[keep_idx], seg_ids[keep_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",               default="trajectories_fixed.pkl")
    parser.add_argument("--out",               default=None)
    parser.add_argument("--epochs",            type=int,   default=120)
    parser.add_argument("--batch",             type=int,   default=32)
    parser.add_argument("--embedding_dim",     type=int,   default=128)
    parser.add_argument("--num_embeddings",    type=int,   default=512)
    parser.add_argument("--hidden_channels",   type=int,   default=256)
    parser.add_argument("--lr",                type=float, default=1e-4)
    parser.add_argument("--beta_max",          type=float, default=0.05)
    parser.add_argument("--lambda_phys",       type=float, default=1.0,
                        help="Weight on direction consistency loss")
    parser.add_argument("--lambda_length",     type=float, default=0.5,
                        help="Weight on trajectory length loss")
    parser.add_argument("--cls_warmup_start",  type=int,   default=15)
    parser.add_argument("--cls_warmup_end",    type=int,   default=40)
    parser.add_argument("--dead_threshold",    type=float, default=0.5)
    parser.add_argument("--val_split",         type=float, default=0.2)
    parser.add_argument("--seed",              type=int,   default=42)
    parser.add_argument("--debug_grads",       action="store_true")
    parser.add_argument("--diag_every",        type=int,   default=5)
    parser.add_argument("--fast",              action="store_true",
                        help="20%% segments, 15 epochs — ~5 min")
    parser.add_argument("--normal_speed",      action="store_true",
                        help="50%% segments, 40 epochs — ~15 min")
    args = parser.parse_args()

    if args.fast:
        args.epochs     = 15
        args.diag_every = 0
        print("*** FAST MODE: 15 epochs, 20% segments ***")
    if args.normal_speed:
        args.epochs     = 40
        args.diag_every = 5
        print("*** NORMAL SPEED: 40 epochs, 50% segments ***")

    if args.out is None:
        from datetime import datetime
        ts   = datetime.now().strftime("%m%d_%H%M")
        tag  = ("fast"   if args.fast         else
                "normal" if args.normal_speed else
                f"ep{args.epochs}")
        args.out = (f"vqvae_{tag}_d{args.embedding_dim}_k{args.num_embeddings}"
                    f"_lp{args.lambda_phys}_ll{args.lambda_length}"
                    f"_b{args.beta_max}_{ts}.pth")
    print(f"Output → {args.out}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"],    dtype=torch.float32)
    y       = torch.tensor(data["y"],    dtype=torch.long)
    seg_ids = data.get("seg_ids", None)
    class_names = data["labels"]
    num_classes  = len(class_names)

    feat_min = torch.tensor(data["feat_min"], dtype=torch.float32)
    feat_max = torch.tensor(data["feat_max"], dtype=torch.float32)

    # ── subsample by segment (keeps segment integrity) ────────────────────
    if seg_ids is None:
        # old pkl without seg_ids — fall back to window subsample
        seg_ids = np.arange(len(X)).astype(str)
        print("WARNING: no seg_ids in pkl — using window-level split (leaky)")

    seg_ids = np.array(seg_ids)

    if args.fast:
        X, y, seg_ids = subsample_by_segment(X, y, seg_ids, 0.20,
                                              num_classes, args.seed)
        print(f"Fast: {len(X)} windows")
    if args.normal_speed:
        X, y, seg_ids = subsample_by_segment(X, y, seg_ids, 0.50,
                                              num_classes, args.seed)
        print(f"Normal: {len(X)} windows")

    print(f"Dataset : {len(X)} windows  shape={tuple(X.shape)}  "
          f"classes={class_names}")
    class_counts = np.bincount(y.numpy(), minlength=num_classes)
    print(f"Class dist : "
          f"{ {class_names[i]: int(c) for i,c in enumerate(class_counts)} }")
    cw = torch.tensor([1.0 / max(c,1) for c in class_counts],
                      dtype=torch.float32)
    cw = (cw / cw.sum() * num_classes).to(device)
    print(f"Weights    : "
          f"{ {class_names[i]: round(float(w),3) for i,w in enumerate(cw.cpu())} }")
    print(f"\nCoord        : RELATIVE (per-trajectory zero-mean)")
    print(f"Direction loss: lambda_phys={args.lambda_phys}")
    print(f"Length loss   : lambda_length={args.lambda_length}")
    print(f"Beta warmup   : 0 → ep{args.cls_warmup_start}, "
          f"ramp to {args.beta_max} by ep{args.cls_warmup_end}")

    # ── segment-level split ───────────────────────────────────────────────
    trn_indices, val_indices = segment_split(
        X, y, seg_ids, args.val_split, args.seed)

    trn_labels     = y[trn_indices].numpy()
    trn_counts     = np.bincount(trn_labels, minlength=num_classes)
    sample_weights = torch.tensor(
        [1.0 / max(trn_counts[yi], 1) for yi in trn_labels])
    sampler = WeightedRandomSampler(sample_weights,
                                    num_samples=len(trn_indices),
                                    replacement=True)

    trn_ds = TensorDataset(X[trn_indices], y[trn_indices])
    val_ds = TensorDataset(X[val_indices], y[val_indices])

    trn_loader   = DataLoader(trn_ds, batch_size=args.batch, sampler=sampler)
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    val_x_loader = DataLoader(TensorDataset(X[val_indices]),
                               batch_size=args.batch, shuffle=False)

    model = VQVAE(
        in_channels=5,
        embedding_dim=args.embedding_dim,
        num_embeddings=args.num_embeddings,
        hidden_channels=args.hidden_channels,
        num_classes=num_classes,
        dead_threshold=args.dead_threshold,
    ).to(device)
    print(f"\nVQ-VAE params: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-5)

    best_val_acc = -1.0
    history      = []

    from datetime import datetime
    recon_base = os.path.join("recon_images",
                              datetime.now().strftime("%Y%m%d_%H%M%S") + "_live")
    os.makedirs(recon_base, exist_ok=True)
    print(f"Live recon images → {recon_base}/epoch-NNN/")

    print(f"\n{'Ep':>4} {'Beta':>6} {'Loss':>8} {'Recon':>7} "
          f"{'Dir':>7} {'Len':>7} {'VQ':>6} {'Cls':>7} "
          f"{'PP':>6} {'TrnAcc':>7} {'ValAcc':>7}")
    print("-" * 96)

    for epoch in range(1, args.epochs + 1):
        beta = get_beta(epoch, args.beta_max,
                        args.cls_warmup_start, args.cls_warmup_end)
        print(f"Epoch {epoch}/{args.epochs}  beta={beta:.4f}")

        trn, trn_acc = train_epoch(
            model, trn_loader, optimiser, device,
            beta, args.lambda_phys, args.lambda_length, cw,
            feat_min, feat_max,
            debug_grads=args.debug_grads)
        val, val_acc = eval_epoch(
            model, val_loader, device,
            beta, args.lambda_phys, args.lambda_length, cw,
            feat_min, feat_max)
        scheduler.step()

        print(f"{epoch:>4d} {beta:>6.4f} {trn['total']:>8.5f} "
              f"{trn['recon']:>7.5f} {trn['dir']:>7.5f} "
              f"{trn['length']:>7.5f} {trn['vq']:>6.4f} "
              f"{trn['cls']:>7.4f} {trn['pp']:>6.1f} "
              f"{trn_acc*100:>6.2f}% {val_acc*100:>6.2f}%")

        if args.diag_every > 0 and epoch % args.diag_every == 0:
            codebook_diagnostic(model, val_x_loader, device,
                                 args.num_embeddings)

        if epoch % 10 == 0:
            epoch_reconstruction(
                model, X, y, class_names,
                feat_min.tolist(), feat_max.tolist(),
                epoch, recon_base, n_samples=20,
                batch=args.batch, device=device,
            )

        history.append({
            "epoch": epoch, "beta": beta,
            **{f"trn_{k}": v for k, v in trn.items()},
            "trn_acc": trn_acc,
            **{f"val_{k}": v for k, v in val.items()},
            "val_acc": val_acc,
        })

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state":  model.state_dict(),
                "args":         vars(args),
                "class_names":  class_names,
                "num_classes":  num_classes,
                "history":      history,
                "feat_min":     feat_min.tolist(),
                "feat_max":     feat_max.tolist(),
            }, args.out)

    print(f"\nBest val acc : {best_val_acc*100:.2f}%")
    print(f"Saved → {args.out}  ({os.path.getsize(args.out)//1024} KB)")


if __name__ == "__main__":
    main()