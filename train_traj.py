"""
Train VQ-VAE on trajectory data.

Usage:
  python train_traj.py --dataset synthetic [--epochs 100]
  python train_traj.py --dataset ais [--epochs 50]
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import argparse

from traj_vq import TrajectoryVQVAE
from traj_gen import TrajectoryDataset
from ais_traj_dataset import AISTrajectoryDataset


###################
# Dataset factory #
###################

def create_dataset(dataset_type):
    if dataset_type == 'synthetic':
        print("Generating synthetic trajectories...")
        return TrajectoryDataset(
            num_trajectories=100_000,
            trajectory_length=512,
            window_sizes=[64],
            abnormal_prob=0.1
        )

    elif dataset_type == 'ais':
        print("Loading AIS trajectory data...")
        csv_files = [
            'jan_ais.csv',
            'apr_ais.csv',
            'july_ais.csv',
        ]

        datasets = []
        for csv in csv_files:
            if os.path.exists(csv):
                datasets.append(AISTrajectoryDataset(csv, window_size=64, max_windows=30_000))
            else:
                print(f"  Warning: {csv} not found, skipping")

        if not datasets:
            raise FileNotFoundError(
                "No AIS CSV files found.\nRun: python download_all_datasets.py"
            )

        combined = ConcatDataset(datasets)
        print(f"Total: {len(combined):,} training windows\n")
        return combined

    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


#################
# Visualization #
#################

def visualize_reconstruction(orig, recon, step, out_dir="output"):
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
    plt.savefig(f"{out_dir}/recon/recon_{step:06d}.png")
    plt.close()


############
# Training #
############

def train(dataset, num_epochs, filename):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice:  {device}")

    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = TrajectoryVQVAE(
        embedding_dim=128,
        num_embeddings=1024,
        commitment_cost=0.5
    ).to(device)

    optimizer   = optim.Adam(model.parameters(), lr=2e-4)
    global_step = 0

    for epoch in range(num_epochs):
        for batch in dataloader:
            windows, descriptions, labels = batch
            x = windows[-1].to(device)   # (B, 64, 2)

            x_recon, vq_loss = model(x)

            recon_loss    = F.mse_loss(x_recon, x)
            velocity_orig = x[:, 1:]      - x[:, :-1]
            velocity_recon= x_recon[:, 1:] - x_recon[:, :-1]
            velocity_loss = F.mse_loss(velocity_recon, velocity_orig)
            loss          = recon_loss + vq_loss + velocity_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{global_step}], "
                      f"Loss: {loss.item():.4f}, Recon: {recon_loss.item():.4f}, "
                      f"VQ: {vq_loss.item():.4f}")
                visualize_reconstruction(x[0], x_recon[0], step=global_step)

            global_step += 1

    torch.save(model.state_dict(), f"{filename}.pth")
    print("\nTraining complete. Model saved to trajectory_seq_vqvae.pth")


###############
# Entry point #
###############

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='synthetic', choices=['synthetic', 'ais'])
    parser.add_argument('--epochs',  type=int, default=100)
    parser.add_argument('--out', default="trajectory_seq_vqvae")
    args = parser.parse_args()

    dataset_type = args.dataset
    num_epochs = args.epochs
    filename = args.out

    dataset    = create_dataset(dataset_type)
    print(f"Dataset: {dataset_type}")
    print(f"Epochs:  {num_epochs}\n")


    train(dataset, num_epochs, filename)