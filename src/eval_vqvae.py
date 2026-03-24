"""
eval_vqvae.py
=============
Evaluate a trained VQ-VAE checkpoint on the held-out validation set.

Reports per-class accuracy, precision, recall, F1, and macro / weighted
aggregate metrics.  Uses the same segment-level split as training so the
validation windows are exactly the same ones held out during training.

Usage
-----
    python eval_vqvae.py --pth out/models/vqvae_ep120_d128_k512_...pth

    # Custom config or pkl:
    python eval_vqvae.py --pth out/models/vqvae_...pth \\
        --config config/ablation.yaml --pkl out/pickles/my_data.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src._model_def import VQVAE
from src.config import add_config_arg, load_config, merge_cli, resolve_device


# =============================================================================
# Train / val split — must match train_vqvae.py exactly
# =============================================================================

def segment_split(
    seg_ids:   np.ndarray,
    val_frac:  float,
    seed:      int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reproduce the same segment-level split used during training.

    The split is determined entirely by seg_ids, val_frac, and seed — no
    state is saved in the checkpoint.  As long as the pkl and these two
    parameters match training, the validation windows are identical.
    """
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val    = max(1, int(len(unique_segs) * val_frac))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


# =============================================================================
# Metrics
# =============================================================================

def print_metrics(
    preds:       np.ndarray,
    labels_arr:  np.ndarray,
    class_names: list[str],
) -> None:
    """
    Print per-class and aggregate classification metrics to stdout.

    Metrics
    -------
    acc       : per-class accuracy (TP / all true positives for class)
    precision : TP / (TP + FP)
    recall    : TP / (TP + FN)  — most informative for the minority class
    F1        : harmonic mean of precision and recall
    macro F1  : unweighted mean F1 across classes
    weighted F1: F1 weighted by class support
    """
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(preds, labels_arr):
        cm[l, p] += 1

    print(f"\nConfusion matrix (rows=true, cols=pred):")
    header = "          " + "  ".join(f"{n:>10}" for n in class_names)
    print(header)
    for i, name in enumerate(class_names):
        row = f"{name:>9} " + "  ".join(f"{cm[i, j]:>10d}" for j in range(num_classes))
        print(row)

    print(f"\nPer-class metrics:")
    f1_scores = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-8)
        f1_scores.append(f1)
        acc = tp / max(cm[i, :].sum(), 1)
        print(
            f"  {name:>10}  acc={acc*100:.2f}%  "
            f"precision={precision*100:.2f}%  "
            f"recall={recall*100:.2f}%  "
            f"F1={f1*100:.2f}%  "
            f"n={cm[i, :].sum()}"
        )

    overall_acc = (preds == labels_arr).mean()
    macro_f1    = np.mean(f1_scores)
    weighted_f1 = (
        sum(f1_scores[i] * cm[i, :].sum() for i in range(num_classes))
        / len(labels_arr)
    )

    print(f"\nOverall accuracy : {overall_acc*100:.2f}%")
    print(f"Macro F1         : {macro_f1*100:.2f}%")
    print(f"Weighted F1      : {weighted_f1*100:.2f}%")


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained VQ-VAE checkpoint"
    )
    add_config_arg(parser)
    parser.add_argument("--pth",       required=True, help="Path to .pth checkpoint")
    parser.add_argument("--pkl",       default=None,  help="Path to .pkl data file")
    parser.add_argument("--batch",     type=int,   default=None)
    parser.add_argument("--val_split", type=float, default=None)
    parser.add_argument("--seed",      type=int,   default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_cli(cfg, {
        "paths.pkl":    args.pkl,
        "split.val_frac": args.val_split,
        "split.seed":   args.seed,
        "eval.batch_size": args.batch,
    })

    pkl_path = args.pkl or cfg.paths.pkl
    device   = torch.device(resolve_device(cfg.misc.device))
    print(f"Device : {device}")

    ckpt = torch.load(args.pth, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"], dtype=torch.float32)
    y       = torch.tensor(data["y"], dtype=torch.long)
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))

    _, val_idx = segment_split(seg_ids, cfg.split.val_frac, cfg.split.seed)
    val_ds     = TensorDataset(X[val_idx], y[val_idx])
    val_loader = DataLoader(val_ds, batch_size=cfg.eval.batch_size, shuffle=False)
    print(f"Val windows: {len(val_idx)}")

    # Reconstruct model from checkpoint args so eval always matches training
    saved = ckpt.get("args", {})
    if isinstance(saved, dict):
        # Flat dict (saved from older scripts or via vars(cfg))
        get = lambda k, default: saved.get(k, default)
    else:
        # Nested SimpleNamespace (saved by this script)
        get = lambda k, default: getattr(saved, k, default)

    model = VQVAE(
        in_channels     = 5,
        embedding_dim   = get("embedding_dim",   cfg.model.embedding_dim),
        num_embeddings  = get("num_embeddings",  cfg.model.num_embeddings),
        hidden_channels = get("hidden_channels", cfg.model.hidden_channels),
        num_classes     = num_classes,
        dead_threshold  = get("dead_threshold",  cfg.model.dead_threshold),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            _, _, _, _, logits, _ = model(X_batch)
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(y_batch)

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    print_metrics(all_preds, all_labels, class_names)


if __name__ == "__main__":
    main()