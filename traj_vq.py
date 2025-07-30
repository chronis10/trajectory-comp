import torch
from torch import nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.beta = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z):
        # z: (B, T, D)
        flat_z = z.reshape(-1, self.embedding_dim)

        # Compute distances to embeddings
        dist = (
            torch.sum(flat_z**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.matmul(flat_z, self.embedding.weight.t())
        )

        encoding_indices = torch.argmin(dist, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.size(0), self.num_embeddings, device=z.device)
        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(encodings, self.embedding.weight).view(z.shape)

        # Loss
        commitment_loss = F.mse_loss(quantized.detach(), z)
        embedding_loss = F.mse_loss(quantized, z.detach())
        loss = self.beta * commitment_loss + embedding_loss

        # Straight-through estimator
        quantized = z + (quantized - z).detach()
        return quantized, loss

class TrajectoryEncoder(nn.Module):
    def __init__(self, input_dim=2, hidden_dims=[64, 128], embedding_dim=64):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Conv1d(in_dim, h_dim, kernel_size=3, padding=1))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Conv1d(in_dim, embedding_dim, kernel_size=1))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, T, 2) → (B, 2, T)
        x = x.permute(0, 2, 1)
        x = self.encoder(x)  # (B, D, T)
        x = x.permute(0, 2, 1)  # (B, T, D)
        return x

class TrajectoryDecoder(nn.Module):
    def __init__(self, embedding_dim=64, hidden_dims=[128, 64], output_dim=2):
        super().__init__()
        layers = []
        in_dim = embedding_dim
        for h_dim in hidden_dims:
            layers.append(nn.Conv1d(in_dim, h_dim, kernel_size=3, padding=1))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Conv1d(in_dim, output_dim, kernel_size=1))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, T, D) → (B, D, T)
        x = x.permute(0, 2, 1)
        x = self.decoder(x)  # (B, 2, T)
        return x.permute(0, 2, 1)  # (B, T, 2)

class TrajectoryVQVAE(nn.Module):
    def __init__(self, embedding_dim=64, num_embeddings=512, commitment_cost=0.25):
        super().__init__()
        self.encoder = TrajectoryEncoder(embedding_dim=embedding_dim)
        self.quantizer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.decoder = TrajectoryDecoder(embedding_dim=embedding_dim)

    def forward(self, x):
        # x: (B, T, 2)
        z = self.encoder(x)
        z = F.normalize(z, dim=-1)
        z_q, vq_loss = self.quantizer(z)
        x_recon = self.decoder(z_q)
        return x_recon, vq_loss
