import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traj_gen import FishingTrajectoryDataset, TrajectoryDataset
from traj_vq import TrajectoryVQVAE

_ROOT = Path(__file__).resolve().parent.parent
TRAINED = _ROOT / "trained"
CKPT = TRAINED / "trajectory_vqvae.pth"

BATCH_SIZE = 32
EPOCHS = 100
LR = 2e-4
LAMBDA_CLS = 4.0
EMBEDDING_DIM = 64
NUM_EMBEDDINGS = 512
INPUT_DIM = 5
COMMIT_COST = 0.25
LOG_EVERY = 10


def compute_class_weights(dataset, train_indices, device):
    """
    Compute class weights for weighted CrossEntropy.
    Uses actual point-level fishing ratio across all training trajectories
    rather than trajectory-level majority votes, because the window sampler
    still draws fishing-dominated windows even from balanced trajectories.
    Sailing weight gets an extra 1.5x boost on top of inverse-frequency
    to compensate for the within-trajectory imbalance that the sampler can't fix.
    """
    all_pts = [dataset.point_labels[i] for i in train_indices]
    total_pts = sum(len(p) for p in all_pts)
    fishing_pts = sum(int(p.sum()) for p in all_pts)
    sailing_pts = total_pts - fishing_pts

    if fishing_pts < 1:
        fishing_pts = 1
    if sailing_pts < 1:
        sailing_pts = 1

    # inverse-frequency weights, then bump sailing by 1.5x
    w0 = (total_pts / (2 * sailing_pts)) * 1.5
    w1 = total_pts / (2 * fishing_pts)
    weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
    print(f"  Class weights  sailing: {w0:.3f}  fishing: {w1:.3f}")
    return weights


def train(use_real_data: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if use_real_data:
        full_dataset = FishingTrajectoryDataset(
            pickle_path=str(_ROOT / "data" / "processed" / "trajectories.pkl"),
            window_sizes=[64],
        )
        num_classes = 2

        print("\nSplitting by trajectory ID (80/20):")
        train_idx, _ = full_dataset.split_by_traj_id(test_frac=0.2, seed=42)
        train_dataset = Subset(full_dataset, train_idx)

        sample_weights = full_dataset.get_sample_weights(indices=train_idx)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                  sampler=sampler, num_workers=0)
        class_weights = compute_class_weights(full_dataset, train_idx, device)

    else:
        full_dataset = TrajectoryDataset(
            num_trajectories=5000,
            trajectory_length=512,
            window_sizes=[64],
        )
        num_classes = len(full_dataset.pattern_to_label)
        train_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE,
                                  shuffle=True, num_workers=0)
        class_weights = None

    print(f"Training on {len(train_loader.dataset)} trajectories, {len(train_loader)} batches/epoch")

    model = TrajectoryVQVAE(
        input_dim=INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        num_embeddings=NUM_EMBEDDINGS,
        commitment_cost=COMMIT_COST,
        num_classes=num_classes,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nStarting training for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        totals = {"recon": 0.0, "vq": 0.0, "vel": 0.0, "cls": 0.0, "total": 0.0}
        n_batches = 0

        for windows, _, labels in train_loader:
            x = windows[-1].to(device)
            labels = labels.to(device)

            x_recon, vq_loss, logits = model(x)

            recon_loss = F.mse_loss(x_recon, x)
            velocity_loss = F.mse_loss(
                x_recon[:, 1:] - x_recon[:, :-1],
                x[:, 1:] - x[:, :-1]
            )
            cls_loss = F.cross_entropy(logits, labels, weight=class_weights)
            total_loss = recon_loss + vq_loss + velocity_loss + LAMBDA_CLS * cls_loss

            optimiser.zero_grad()
            total_loss.backward()
            optimiser.step()

            totals["recon"] += recon_loss.item()
            totals["vq"] += vq_loss.item()
            totals["vel"] += velocity_loss.item()
            totals["cls"] += cls_loss.item()
            totals["total"] += total_loss.item()
            n_batches += 1

        if epoch % LOG_EVERY == 0 or epoch == 1:
            avg = {k: v / n_batches for k, v in totals.items()}
            print(
                f"Epoch {epoch:>3}/{EPOCHS}  "
                f"total={avg['total']:.4f}  recon={avg['recon']:.4f}  "
                f"vq={avg['vq']:.4f}  vel={avg['vel']:.4f}  cls={avg['cls']:.4f}"
            )

    TRAINED.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_classes": num_classes,
            "embedding_dim": EMBEDDING_DIM,
            "num_embeddings": NUM_EMBEDDINGS,
            "input_dim": INPUT_DIM,
        },
        CKPT,
    )
    print(f"\nCheckpoint saved to {CKPT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Train on real AIS data (default: synthetic)")
    args = parser.parse_args()
    train(use_real_data=args.real)