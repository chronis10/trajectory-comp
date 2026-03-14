"""
Mirror of encoder: (B, T, embedding_dim) → (B, T, output_dim)
"""

from torch import nn


class TrajectoryDecoder(nn.Module):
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