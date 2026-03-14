"""
train_traj.py
-------------
Trains the TrajectoryVQVAE model on any fishing trajectory pickle.

Usage (from project root):
    python src/train/train_traj.py --data data/processed/trajectories.pkl
    python src/train/train_traj.py --data data/processed/static_windows_128.pkl
    python src/train/train_traj.py --data data/processed/trajectories.pkl --synthetic
    python src/train/train_traj.py --data data/processed/trajectories.pkl --seed 42
"""

import argparse
import sys
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets_torch import FishingDataset, SyntheticTrajectoryDataset
from models         import TrajectoryVQVAE

_ROOT   = Path(__file__).resolve().parent.parent.parent
TRAINED = _ROOT / "trained"
CKPT    = TRAINED / "trajectory_vqvae.pth"

BATCH_SIZE     = 32
EPOCHS         = 100
LR             = 2e-4
LAMBDA_CLS     = 1.0
EMBEDDING_DIM  = 64
NUM_EMBEDDINGS = 512
INPUT_DIM      = 5
COMMIT_COST    = 0.25
LOG_EVERY      = 10


def compute_class_weights(dataset, train_indices, device):
    all_pts     = [dataset.point_labels[i] for i in train_indices]
    total_pts   = sum(len(p) for p in all_pts)
    fishing_pts = sum(int(p.sum()) for p in all_pts)
    sailing_pts = total_pts - fishing_pts
    fishing_pts = max(fishing_pts, 1)
    sailing_pts = max(sailing_pts, 1)
    w0 = (total_pts / (2 * sailing_pts)) * 1.5
    w1 =  total_pts / (2 * fishing_pts)
    print(f"  Class weights  sailing: {w0:.3f}  fishing: {w1:.3f}")
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def train(data_path: str, use_synthetic: bool = False, seed: int = 0):
    """
    Train and return the model. Also saves checkpoint to trained/trajectory_vqvae.pth.
    Accepts a seed so compare_methods.py can run multiple independent runs.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if use_synthetic:
        full_dataset  = SyntheticTrajectoryDataset(
            num_trajectories=5000, trajectory_length=512, window_sizes=[64])
        num_classes   = len(full_dataset.pattern_to_label)
        train_loader  = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        class_weights = None
    else:
        full_dataset = FishingDataset(data_path, window_size=64)
        num_classes  = 2

        print("\nSplitting by trajectory ID (80/20):")
        train_idx, _ = full_dataset.split_by_traj_id(test_frac=0.2, seed=42)
        train_dataset = Subset(full_dataset, train_idx)

        sample_weights = full_dataset.get_sample_weights(indices=train_idx)
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(train_dataset), replacement=True)
        train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                   sampler=sampler, num_workers=0)
        class_weights = compute_class_weights(full_dataset, train_idx, device)

    print(f"Training on {len(train_loader.dataset)} records, {len(train_loader)} batches/epoch")

    model = TrajectoryVQVAE(
        input_dim=INPUT_DIM, embedding_dim=EMBEDDING_DIM,
        num_embeddings=NUM_EMBEDDINGS, commitment_cost=COMMIT_COST,
        num_classes=num_classes,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nStarting training for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        totals    = {"recon": 0.0, "vq": 0.0, "vel": 0.0, "cls": 0.0, "total": 0.0}
        n_batches = 0

        for x, _, labels in train_loader:
            if isinstance(x, (list, tuple)):
                x = x[-1]
            x      = x.to(device)
            labels = labels.to(device)

            x_recon, vq_loss, logits = model(x)

            recon_loss    = F.mse_loss(x_recon, x)
            velocity_loss = F.mse_loss(x_recon[:, 1:] - x_recon[:, :-1],
                                       x[:, 1:] - x[:, :-1])
            cls_loss      = F.cross_entropy(logits, labels, weight=class_weights)
            total_loss    = recon_loss + vq_loss + velocity_loss + LAMBDA_CLS * cls_loss

            optimiser.zero_grad()
            total_loss.backward()
            optimiser.step()

            totals["recon"] += recon_loss.item()
            totals["vq"]    += vq_loss.item()
            totals["vel"]   += velocity_loss.item()
            totals["cls"]   += cls_loss.item()
            totals["total"] += total_loss.item()
            n_batches += 1

        if epoch % LOG_EVERY == 0 or epoch == 1:
            avg = {k: v / n_batches for k, v in totals.items()}
            print(f"Epoch {epoch:>3}/{EPOCHS}  total={avg['total']:.4f}  "
                  f"recon={avg['recon']:.4f}  vq={avg['vq']:.4f}  "
                  f"vel={avg['vel']:.4f}  cls={avg['cls']:.4f}")

    TRAINED.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict":     model.state_dict(),
        "num_classes":    num_classes,
        "embedding_dim":  EMBEDDING_DIM,
        "num_embeddings": NUM_EMBEDDINGS,
        "input_dim":      INPUT_DIM,
        "data_path":      str(data_path),
    }, CKPT)
    print(f"\nCheckpoint saved to {CKPT}")

    model.eval()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed",      type=int, default=0)
    args = parser.parse_args()
    train(data_path=args.data, use_synthetic=args.synthetic, seed=args.seed)