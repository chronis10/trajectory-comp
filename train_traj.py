import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

from traj_gen import TrajectoryDataset  # your updated dataset
from traj_vq import TrajectoryVQVAE     # your new model

# -----------------------------------------
# Visualization function
# -----------------------------------------
def visualize_reconstruction(orig, recon, step, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    orig = orig.detach().cpu().numpy()
    recon = recon.detach().cpu().numpy()

    fig, ax = plt.subplots(1, 2, figsize=(8, 3))

    ax[0].plot(orig[:, 0], orig[:, 1], '-o', color='blue', markersize=3)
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


# -----------------------------------------
# Training function
# -----------------------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset and loader
    dataset = TrajectoryDataset(
        num_trajectories=100_000,
        trajectory_length=512,
        window_sizes=[64],
        abnormal_prob=0.1  # Set desired abnormal frequency here
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Model and optimizer
    model = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024,commitment_cost=0.5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=2e-4)

    # Training loop
    num_epochs = 100
    global_step = 0
    for epoch in range(num_epochs):
        for batch in dataloader:
            # batch is a list: [ [B, T, 2] ] from window_sizes
            windows, descriptions, labels = batch
            x = windows[-1].to(device)  # take the longest window
            x_recon, vq_loss = model(x)

            recon_loss = F.mse_loss(x_recon, x)
            velocity_orig = x[:, 1:] - x[:, :-1]
            velocity_recon = x_recon[:, 1:] - x_recon[:, :-1]
            velocity_loss = F.mse_loss(velocity_recon, velocity_orig)
            loss = recon_loss + vq_loss+ velocity_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{global_step}], "
                      f"Loss: {loss.item():.4f}, Recon: {recon_loss.item():.4f}, VQ: {vq_loss.item():.4f}")

                visualize_reconstruction(x[0], x_recon[0], step=global_step)

            global_step += 1

    torch.save(model.state_dict(), "trajectory_seq_vqvae.pth")
    print("Training complete. Model saved.")


# -----------------------------------------
# Entry point
# -----------------------------------------
if __name__ == "__main__":
    train()
