"""
VQ-VAE model for trajectory encoding with joint reconstruction + classification.

Architecture:
  Input (B, T, 5)
       │
  TrajectoryEncoder  →  z (B, T, D)  [L2-normalised]
       │
  VectorQuantizer    →  z_q (B, T, D)  +  vq_loss
       │                      │
  TrajectoryDecoder      ClassifierHead
       │                      │
  x_recon (B, T, 5)      logits (B, num_classes)

forward() → (x_recon, vq_loss, logits)
encode()  → z_q only  (inference)
"""

import torch.nn.functional as F
from torch import nn

from .classifier_head      import ClassifierHead
from .trajectory_decoder   import TrajectoryDecoder
from .trajectory_encoder   import TrajectoryEncoder
from .vector_quantizer     import VectorQuantizer


class TrajectoryVQVAE(nn.Module):
    def __init__(self, input_dim=5, embedding_dim=64,
                 num_embeddings=512, commitment_cost=0.25, num_classes=2):
        super().__init__()
        self.encoder         = TrajectoryEncoder(input_dim, embedding_dim=embedding_dim)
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