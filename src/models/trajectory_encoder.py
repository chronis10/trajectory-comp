"""
Conv1D stack: (B, T, input_dim) → (B, T, embedding_dim)
"""

from torch import nn


class TrajectoryEncoder(nn.Module):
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