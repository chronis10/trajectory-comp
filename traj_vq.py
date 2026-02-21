"""
traj_vq.py
----------
VQ-VAE for trajectory encoding with joint reconstruction + classification.

Architecture:
  Input (B, T, 5)
       │
  Encoder  →  z (B, T, D)
       │
  VectorQuantizer  →  z_q (B, T, D)  +  vq_loss
       │                    │
  Decoder              ClassifierHead
       │                    │
  x_recon (B, T, 5)    logits (B, num_classes)
"""

import torch
from torch import nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
class VectorQuantizer(nn.Module):
    """
    Discrete bottleneck.  Maintains a codebook of `num_embeddings` vectors.
    Replaces each encoder output with the nearest codebook entry (straight-
    through estimator for gradients).
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.beta = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z):
        # z: (B, T, D)
        flat_z = z.reshape(-1, self.embedding_dim)              # (B*T, D)

        dist = (
            torch.sum(flat_z ** 2, dim=1, keepdim=True)        # (B*T, 1)
            + torch.sum(self.embedding.weight ** 2, dim=1)      # (K,)
            - 2 * torch.matmul(flat_z, self.embedding.weight.t())  # (B*T, K)
        )

        encoding_indices = torch.argmin(dist, dim=1).unsqueeze(1)   # (B*T, 1)
        encodings = torch.zeros(
            encoding_indices.size(0), self.num_embeddings, device=z.device
        )
        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(encodings, self.embedding.weight).view(z.shape)

        embedding_loss  = F.mse_loss(quantized,          z.detach())
        commitment_loss = F.mse_loss(quantized.detach(), z)
        loss = embedding_loss + self.beta * commitment_loss

        # Straight-through estimator
        quantized = z + (quantized - z).detach()
        return quantized, loss


# ─────────────────────────────────────────────────────────────────────────────
class TrajectoryEncoder(nn.Module):
    """
    1D CNN encoder.  Maps (B, T, input_dim) → (B, T, embedding_dim).
    Each timestep sees its local neighbourhood (kernel=3).
    """
    def __init__(self, input_dim: int = 5,
                 hidden_dims: list = [64, 128],
                 embedding_dim: int = 64):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers += [
                nn.Conv1d(in_dim, h_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            ]
            in_dim = h_dim
        layers.append(nn.Conv1d(in_dim, embedding_dim, kernel_size=1))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, T, C) → permute → (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.encoder(x)     # (B, D, T)
        return x.permute(0, 2, 1)  # (B, T, D)


# ─────────────────────────────────────────────────────────────────────────────
class TrajectoryDecoder(nn.Module):
    """
    Mirror of the encoder.  Maps (B, T, embedding_dim) → (B, T, output_dim).
    output_dim should match the input feature count (5).
    """
    def __init__(self, embedding_dim: int = 64,
                 hidden_dims: list = [128, 64],
                 output_dim: int = 5):
        super().__init__()
        layers = []
        in_dim = embedding_dim
        for h_dim in hidden_dims:
            layers += [
                nn.Conv1d(in_dim, h_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            ]
            in_dim = h_dim
        layers.append(nn.Conv1d(in_dim, output_dim, kernel_size=1))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.decoder(x)
        return x.permute(0, 2, 1)  # (B, T, output_dim)


# ─────────────────────────────────────────────────────────────────────────────
class ClassifierHead(nn.Module):
    """
    Lightweight classification head that operates on the quantized latent
    sequence z_q of shape (B, T, D).

    Pools over time → linear projection → class logits.
    """
    def __init__(self, embedding_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)   # (B, D, T) → (B, D, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),                      # (B, D)
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, z_q):
        # z_q: (B, T, D) → (B, D, T) for pooling
        x = z_q.permute(0, 2, 1)    # (B, D, T)
        x = self.pool(x)             # (B, D, 1)
        return self.classifier(x)    # (B, num_classes)


# ─────────────────────────────────────────────────────────────────────────────
class TrajectoryVQVAE(nn.Module):
    """
    Full VQ-VAE with joint reconstruction and classification.

    forward() returns:
      x_recon  : (B, T, 5)          — reconstructed 5-feature trajectory
      vq_loss  : scalar              — codebook + commitment loss
      logits   : (B, num_classes)    — classification logits from z_q
    """
    def __init__(self,
                 input_dim: int = 5,
                 embedding_dim: int = 64,
                 num_embeddings: int = 512,
                 commitment_cost: float = 0.25,
                 num_classes: int = 10):
        super().__init__()
        self.encoder    = TrajectoryEncoder(input_dim=input_dim, embedding_dim=embedding_dim)
        self.quantizer  = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder    = TrajectoryDecoder(embedding_dim=embedding_dim, output_dim=input_dim)
        self.classifier_head = ClassifierHead(embedding_dim=embedding_dim,
                                              num_classes=num_classes)

    def forward(self, x):
        # x: (B, T, 5)
        z      = self.encoder(x)                    # (B, T, D)
        z      = F.normalize(z, dim=-1)             # L2-normalize each latent vector
        z_q, vq_loss = self.quantizer(z)            # (B, T, D), scalar

        x_recon = self.decoder(z_q)                 # (B, T, 5)
        logits  = self.classifier_head(z_q)         # (B, num_classes)

        return x_recon, vq_loss, logits

    def encode(self, x):
        """Returns quantized latent z_q without decoding — useful for inference."""
        z = self.encoder(x)
        z = F.normalize(z, dim=-1)
        z_q, _ = self.quantizer(z)
        return z_q