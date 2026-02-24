"""
traj_vq.py
----------
VQ-VAE for trajectory encoding with joint reconstruction + classification.

Architecture:
  Input (B, T, 5)
       │
  Encoder  →  z (B, T, D)  [L2-normalised]
       │
  VectorQuantizer  →  z_q (B, T, D)  +  vq_loss
       │                    │
  Decoder              ClassifierHead
       │                    │
  x_recon (B, T, 5)    logits (B, num_classes)

forward() → (x_recon, vq_loss, logits)
encode()  → z_q only  (inference)
"""

import torch
from torch import nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Discrete bottleneck with straight-through gradient estimator.
    Codebook: num_embeddings vectors of size embedding_dim.
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float):
        super().__init__()
        self.embedding_dim  = embedding_dim
        self.num_embeddings = num_embeddings
        self.beta           = commitment_cost
        self.embedding      = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)

    def forward(self, z):
        # z: (B, T, D)
        flat = z.reshape(-1, self.embedding_dim)   # (B*T, D)
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            + self.embedding.weight.pow(2).sum(1)
            - 2 * flat @ self.embedding.weight.t()
        )
        idx      = dist.argmin(1, keepdim=True)
        one_hot  = torch.zeros(idx.size(0), self.num_embeddings, device=z.device)
        one_hot.scatter_(1, idx, 1)
        quantized = (one_hot @ self.embedding.weight).view(z.shape)

        loss      = (F.mse_loss(quantized, z.detach())
                     + self.beta * F.mse_loss(quantized.detach(), z))
        quantized = z + (quantized - z).detach()   # straight-through
        return quantized, loss


class TrajectoryEncoder(nn.Module):
    """Conv1D stack: (B, T, input_dim) → (B, T, embedding_dim)."""
    def __init__(self, input_dim=5, hidden_dims=None, embedding_dim=64):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128]
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Conv1d(in_d, h, 3, padding=1), nn.ReLU()]
            in_d = h
        layers.append(nn.Conv1d(in_d, embedding_dim, 1))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x.permute(0, 2, 1)).permute(0, 2, 1)


class TrajectoryDecoder(nn.Module):
    """Mirror of encoder: (B, T, embedding_dim) → (B, T, output_dim)."""
    def __init__(self, embedding_dim=64, hidden_dims=None, output_dim=5):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        layers, in_d = [], embedding_dim
        for h in hidden_dims:
            layers += [nn.Conv1d(in_d, h, 3, padding=1), nn.ReLU()]
            in_d = h
        layers.append(nn.Conv1d(in_d, output_dim, 1))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.decoder(x.permute(0, 2, 1)).permute(0, 2, 1)


class ClassifierHead(nn.Module):
    """
    (B, T, D) → AdaptiveAvgPool → (B, D) → Linear → (B, num_classes)
    """
    def __init__(self, embedding_dim=64, num_classes=2):
        super().__init__()
        self.pool       = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, z_q):
        return self.classifier(self.pool(z_q.permute(0, 2, 1)))


class TrajectoryVQVAE(nn.Module):
    """Full model. forward() → (x_recon, vq_loss, logits)."""
    def __init__(self, input_dim=5, embedding_dim=64,
                 num_embeddings=512, commitment_cost=0.25, num_classes=2):
        super().__init__()
        self.encoder         = TrajectoryEncoder(input_dim,      embedding_dim=embedding_dim)
        self.quantizer       = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder         = TrajectoryDecoder(embedding_dim, output_dim=input_dim)
        self.classifier_head = ClassifierHead(embedding_dim, num_classes)

    def forward(self, x):
        z            = F.normalize(self.encoder(x), dim=-1)
        z_q, vq_loss = self.quantizer(z)
        return self.decoder(z_q), vq_loss, self.classifier_head(z_q)

    def encode(self, x):
        z = F.normalize(self.encoder(x), dim=-1)
        z_q, _ = self.quantizer(z)
        return z_q