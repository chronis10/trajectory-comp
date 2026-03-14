"""
Discrete bottleneck with straight-through gradient estimator.
Codebook: num_embeddings vectors of size embedding_dim.
"""

import torch
from torch import nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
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