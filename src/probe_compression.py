"""
Linear probe: does the VQ-VAE's compressed representation preserve
classification information?

The claim being tested
----------------------
The VQ-VAE reduces a 512-timestep × 5-feature trajectory to a sequence
of integer codebook indices (one index per timestep, each in [0, K)).
This script asks: if you only see those integers — no raw features at all —
can you still classify fishing vs sailing?

If yes, the compression is information-preserving for this task.
If no, either the codebook hasn't learned discriminative structure, or
the classification head in the VQ-VAE was doing all the work and the
codes themselves are not the reason.

Method
------
1. Load the trained VQ-VAE checkpoint.
2. Run every validation window through the encoder + VQ to get code indices
   of shape (T,) per window — one integer per timestep.
3. Build a code-usage histogram for each window: a K-dim vector where
   entry k = fraction of timesteps assigned to code k.
   This is the "bag of codes" representation — analogous to bag-of-words
   in NLP.  It throws away temporal order but keeps frequency statistics.
4. Fit a logistic regression on the training histograms.
5. Evaluate on the validation histograms.
6. Report per-class and aggregate metrics.

Why logistic regression?
------------------------
It is the weakest possible classifier — linear, no hidden layers, no
temporal modelling.  If it works on the code histograms, it means the
class signal is linearly separable in codebook frequency space, which is
a strong statement about the quality of the compression.

Why histogram (bag-of-codes)?
------------------------------
It is the minimal summary of a code sequence that discards all temporal
information.  If even this is sufficient, the codes are semantically rich.
A follow-up with a sequence model (e.g. 1-gram → n-gram → LSTM on codes)
can only do better — this is the lower bound.

Usage
-----
    python probe_compression.py --pth out/models/vqvae_ep120_...pth

    # Custom pkl or config:
    python probe_compression.py \\
        --pth out/models/vqvae_...pth \\
        --pkl out/pickles/test.pkl \\
        --config config/default.yaml

    # Stronger probe with rbf-kernel SVM instead of logistic regression:
    python probe_compression.py --pth out/models/...pth --probe svm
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
    seg_ids:  np.ndarray,
    val_frac: float,
    seed:     int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val    = max(1, int(len(unique_segs) * val_frac))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


# =============================================================================
# Code index extraction
# =============================================================================

@torch.no_grad()
def extract_code_indices(
    model:   VQVAE,
    X:       torch.Tensor,
    device:  torch.device,
    batch:   int = 64,
) -> np.ndarray:
    """
    Run the encoder + VQ on X and return the code index sequence per window.

    Returns
    -------
    indices : (N, T)  integer array — one codebook index per timestep
    """
    model.eval()
    all_idx = []
    loader = DataLoader(TensorDataset(X), batch_size=batch, shuffle=False)

    for (xb,) in loader:
        xb = xb.to(device)

        # Coordinate decoupling — must match VQVAE.forward exactly
        anchor = xb[:, 0:1, :2]
        x_rel  = xb.clone()
        x_rel[:, :, :2] = xb[:, :, :2] - anchor

        z_e = model.encoder(x_rel)
        z_e = model.pre_vq_ln(z_e)           # (B, T, D)

        # Recompute nearest-code assignment (same logic as EMAVectorQuantizer)
        flat_z = z_e.reshape(-1, z_e.shape[-1])   # (B*T, D)
        dist = (
            flat_z.pow(2).sum(1, keepdim=True)
            + model.vq.embedding.pow(2).sum(1)
            - 2 * flat_z @ model.vq.embedding.t()
        )
        idx = dist.argmin(1).cpu()                 # (B*T,)
        idx = idx.view(xb.shape[0], -1)            # (B, T)
        all_idx.append(idx.numpy())

    return np.concatenate(all_idx, axis=0)   # (N, T)


# =============================================================================
# Histogram (bag-of-codes) representation
# =============================================================================

def codes_to_histograms(
    indices:       np.ndarray,   # (N, T)  integer code indices
    num_embeddings: int,
) -> np.ndarray:
    """
    Convert per-window code index sequences to normalised frequency histograms.

    Each window produces a K-dim vector where entry k is the fraction of
    timesteps assigned to codebook entry k.  Normalised so rows sum to 1.

    Returns
    -------
    histograms : (N, K)  float32
    """
    N, T = indices.shape
    hists = np.zeros((N, num_embeddings), dtype=np.float32)
    for i, row in enumerate(indices):
        counts = np.bincount(row, minlength=num_embeddings)
        hists[i] = counts / T
    return hists


# =============================================================================
# Metrics
# =============================================================================

def print_metrics(
    preds:       np.ndarray,
    labels:      np.ndarray,
    class_names: list[str],
) -> None:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(preds, labels):
        cm[l, p] += 1

    print("\nConfusion matrix (rows=true, cols=pred):")
    print("         " + "  ".join(f"{n:>10}" for n in class_names))
    for i, name in enumerate(class_names):
        print(f"{name:>8} " + "  ".join(f"{cm[i, j]:>10d}" for j in range(num_classes)))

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

    overall = (preds == labels).mean()
    macro   = np.mean(f1s)
    weighted = sum(f1s[i] * cm[i, :].sum() for i in range(num_classes)) / len(labels)
    print(f"\nOverall accuracy : {overall*100:.2f}%")
    print(f"Macro F1         : {macro*100:.2f}%")
    print(f"Weighted F1      : {weighted*100:.2f}%")


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Linear probe on VQ-VAE code histograms. "
            "Tests whether the compressed integer codes alone are sufficient "
            "to classify fishing vs sailing."
        )
    )
    add_config_arg(parser)
    parser.add_argument("--pth",       required=True, help="Path to VQ-VAE .pth checkpoint")
    parser.add_argument("--pkl",       default=None,  help="Path to .pkl data file")
    parser.add_argument("--batch",     type=int,   default=64)
    parser.add_argument("--val_split", type=float, default=None)
    parser.add_argument("--seed",      type=int,   default=None)
    parser.add_argument(
        "--probe",
        choices=["logreg", "svm"],
        default="logreg",
        help=(
            "logreg: logistic regression (default, weakest — lower bound). "
            "svm: RBF-kernel SVM (stronger, slower)."
        ),
    )
    parser.add_argument(
        "--C", type=float, default=1.0,
        help="Regularisation strength for logistic regression / SVM (default: 1.0)."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_cli(cfg, {
        "split.val_frac": args.val_split,
        "split.seed":     args.seed,
    })

    device = torch.device(resolve_device(cfg.misc.device))
    print(f"Device : {device}")

    # ── Load checkpoint ────────────────────────────────────────────────────
    ckpt = torch.load(args.pth, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    num_classes = len(class_names)
    saved = ckpt.get("args", {})
    get   = (lambda k, d: saved.get(k, d)) if isinstance(saved, dict) \
            else (lambda k, d: getattr(saved, k, d))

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

    num_embeddings = model.vq.num_embeddings
    print(f"Codebook size  : {num_embeddings}")
    print(f"Classes        : {class_names}")

    # ── Load data ──────────────────────────────────────────────────────────
    pkl_path = args.pkl or cfg.paths.pkl
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"], dtype=torch.float32)
    y       = np.array(data["y"])
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))

    print(f"Total windows  : {len(X)}")
    counts = np.bincount(y, minlength=num_classes)
    print(f"Class dist     : { {class_names[i]: int(c) for i, c in enumerate(counts)} }")

    trn_idx, val_idx = segment_split(seg_ids, cfg.split.val_frac, cfg.split.seed)
    print(f"Split          : {len(trn_idx)} train / {len(val_idx)} val windows")

    # ── Extract code indices ───────────────────────────────────────────────
    print("\nExtracting code indices …")
    print("  training set …", end=" ", flush=True)
    trn_indices = extract_code_indices(model, X[trn_idx], device, args.batch)
    print(f"done  shape={trn_indices.shape}")

    print("  validation set …", end=" ", flush=True)
    val_indices = extract_code_indices(model, X[val_idx], device, args.batch)
    print(f"done  shape={val_indices.shape}")

    # ── Codebook utilisation summary ───────────────────────────────────────
    all_codes  = np.concatenate([trn_indices.ravel(), val_indices.ravel()])
    used_codes = np.unique(all_codes)
    print(f"\nCodebook utilisation : {len(used_codes)} / {num_embeddings} codes active "
          f"({len(used_codes) / num_embeddings * 100:.1f}%)")

    # ── Build histograms (bag-of-codes) ────────────────────────────────────
    print("\nBuilding code-frequency histograms …")
    trn_hists = codes_to_histograms(trn_indices, num_embeddings)
    val_hists = codes_to_histograms(val_indices, num_embeddings)
    print(f"  train: {trn_hists.shape}  val: {val_hists.shape}")

    trn_labels = y[trn_idx]
    val_labels = y[val_idx]

    # ── Fit probe ──────────────────────────────────────────────────────────
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        raise ImportError(
            "scikit-learn is required for the linear probe.\n"
            "Install it with:  pip install scikit-learn"
        )

    # Standardise important for logistic regression convergence on
    # sparse high-dim histograms where most entries are near-zero.
    scaler    = StandardScaler()
    trn_scaled = scaler.fit_transform(trn_hists)
    val_scaled = scaler.transform(val_hists)

    if args.probe == "logreg":
        print(f"\nFitting logistic regression (C={args.C}) …")
        clf = LogisticRegression(
            C=args.C,
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=cfg.split.seed,
        )
    else:
        print(f"\nFitting RBF-kernel SVM (C={args.C}) …")
        clf = SVC(
            C=args.C,
            kernel="rbf",
            class_weight="balanced",
            probability=False,
            random_state=cfg.split.seed,
        )

    clf.fit(trn_scaled, trn_labels)
    print("  done")

    # ── Evaluate ───────────────────────────────────────────────────────────
    trn_preds = clf.predict(trn_scaled)
    val_preds = clf.predict(val_scaled)

    trn_acc = (trn_preds == trn_labels).mean()
    val_acc = (val_preds == val_labels).mean()

    print(f"\n{'─'*55}")
    print(f"  Probe              : {args.probe}")
    print(f"  Input to probe     : bag-of-codes histogram ({num_embeddings}-dim)")
    print(f"  No raw features used.")
    print(f"{'─'*55}")
    print(f"  Train accuracy     : {trn_acc*100:.2f}%")
    print(f"  Val   accuracy     : {val_acc*100:.2f}%")
    print(f"{'─'*55}")

    print("\n── Validation set detailed metrics ──")
    print_metrics(val_preds, val_labels, class_names)

    # ── Comparison reminder ────────────────────────────────────────────────
    print("\n── Context ──")
    print("  These results use ONLY the compressed integer codes.")
    print("  No raw trajectory features (lat, lon, speed, heading) were seen by the probe.")
    print("  Compare against baselines that receive the full raw signal:")
    print("    LSTM (raw features, 120ep)  : 99.61%  Macro F1: 98.28%")
    print("    CNN  (raw features, 120ep)  : 98.30%  Macro F1: 92.98%")
    print("    VQ-VAE classifier head      : 99.46%  Macro F1: 98.67%")
    print()
    print("  If probe val accuracy is close to these numbers, the compression")
    print("  preserves classification information in the integer codes alone.")


if __name__ == "__main__":
    main()