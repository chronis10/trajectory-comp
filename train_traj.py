"""
train_traj.py
-------------
Trains the VQ-VAE jointly on:
  - Reconstruction loss  (MSE of all 5 features)
  - Velocity loss        (MSE of finite differences)
  - VQ codebook loss
  - Classification loss  (CrossEntropy on the built-in classifier head)

Usage:
  # Train on synthetic data (no download required)
  python train_traj.py

  # Train on real fishing data (requires download_data.py to have run first)
  python train_traj.py --real
"""

import argparse
import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from traj_gen import TrajectoryDataset, FishingTrajectoryDataset
from traj_vq import TrajectoryVQVAE


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────
def visualize_reconstruction(orig, recon, step, out_dir="output"):
    """
    Plot original vs reconstructed trajectory (x, y columns only).
    orig, recon: tensors of shape (T, 5)
    """
    os.makedirs(out_dir, exist_ok=True)
    orig  = orig.detach().cpu().numpy()
    recon = recon.detach().cpu().numpy()

    fig, ax = plt.subplots(1, 2, figsize=(8, 3))

    ax[0].plot(orig[:, 0],  orig[:, 1],  '-o', color='blue',  markersize=3)
    ax[0].set_title("Original")
    ax[0].axis('equal')
    ax[0].axis('off')

    ax[1].plot(recon[:, 0], recon[:, 1], '-o', color='green', markersize=3)
    ax[1].set_title("Reconstructed")
    ax[1].axis('equal')
    ax[1].axis('off')

    plt.tight_layout()
    plt.savefig(f"{out_dir}/recon_{step:04d}.png")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train(use_real_data: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    if use_real_data:
        dataset = FishingTrajectoryDataset(
            pickle_path="data/processed/trajectories.pkl",
            window_sizes=[64],
        )
        num_classes = dataset.num_classes
    else:
        dataset = TrajectoryDataset(
            num_trajectories=100_000,
            trajectory_length=512,
            window_sizes=[64],
            abnormal_prob=0.1,
        )
        num_classes = len(dataset.pattern_to_label)

    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TrajectoryVQVAE(
        input_dim=5,
        embedding_dim=128,
        num_embeddings=1024,
        commitment_cost=0.5,
        num_classes=num_classes,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=2e-4)

    # Weight for classification loss relative to reconstruction loss.
    # Start modest so reconstruction doesn't collapse.
    lambda_cls = 0.5

    # ── Training loop ─────────────────────────────────────────────────────────
    num_epochs = 100
    global_step = 0

    for epoch in range(num_epochs):
        for batch in dataloader:
            windows, descriptions, labels = batch

            # Take the last (and only) window size → (B, W, 5)
            x = windows[-1].to(device)
            labels = labels.to(device)

            x_recon, vq_loss, logits = model(x)

            # Reconstruction: all 5 feature channels
            recon_loss = F.mse_loss(x_recon, x)

            # Velocity: finite differences over time axis (dim=1)
            vel_orig  = x[:, 1:] - x[:, :-1]
            vel_recon = x_recon[:, 1:] - x_recon[:, :-1]
            velocity_loss = F.mse_loss(vel_recon, vel_orig)

            # Classification
            cls_loss = F.cross_entropy(logits, labels)

            loss = recon_loss + vq_loss + velocity_loss + lambda_cls * cls_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % 100 == 0:
                preds   = logits.argmax(dim=1)
                acc     = (preds == labels).float().mean().item()
                print(
                    f"Epoch [{epoch+1:3d}/{num_epochs}] "
                    f"Step [{global_step:6d}] "
                    f"Loss: {loss.item():.4f}  "
                    f"Recon: {recon_loss.item():.4f}  "
                    f"VQ: {vq_loss.item():.4f}  "
                    f"Cls: {cls_loss.item():.4f}  "
                    f"Acc: {acc:.3f}"
                )
                visualize_reconstruction(x[0], x_recon[0], step=global_step)

            global_step += 1

    # Save weights AND config so traj_clas.py can restore the exact architecture.
    torch.save({
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "embedding_dim": 128,
        "num_embeddings": 1024,
        "input_dim": 5,
    }, "better_trajectory_seq_vqvae.pth")
    print("Training complete. Model saved to better_trajectory_seq_vqvae.pth")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Train on real AIS fishing data instead of synthetic")
    args = parser.parse_args()
    train(use_real_data=args.real)