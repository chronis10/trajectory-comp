"""
(B, T, D) → AdaptiveAvgPool → (B, D) → Linear → (B, num_classes)
"""

from torch import nn


class ClassifierHead(nn.Module):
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