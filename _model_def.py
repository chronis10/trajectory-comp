"""
_model_def.py — VQ-VAE for AIS trajectory compression + classification
=======================================================================

Changes from previous version:
  1. Decoder now receives speed+heading at every timestep (kin_proj).
     GRU input: [z_q | PE | anchor_proj | kin_proj] = 4 * embedding_dim
     This gives the decoder direct access to vessel kinematics per step,
     eliminating jitter and drift failures.

  2. PhysicsProjector removed — replaced by direction consistency loss
     in train_vqvae.py using heading analytically.

  3. VQVAE.forward now returns 6 values instead of 7 (phys_delta removed).

Everything else (encoder, VQ, classifier) is unchanged.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, T: int, device):
        return self.pe[:, :T, :].to(device)


# ---------------------------------------------------------------------------
# Dilated Residual Conv1D Block
# ---------------------------------------------------------------------------

class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3,
                      padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3,
                      padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv(x))


# ---------------------------------------------------------------------------
# Encoder — Dilated Conv1D stack  (unchanged)
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    DILATIONS = [1, 2, 4, 8, 16]

    def __init__(self, in_channels: int = 5, embedding_dim: int = 128,
                 hidden_channels: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_proj  = nn.Conv1d(in_channels, hidden_channels,
                                  kernel_size=1, bias=False)
        self.blocks   = nn.Sequential(*[
            DilatedResBlock(hidden_channels, d, dropout)
            for d in self.DILATIONS
        ])
        self.out_proj = nn.Conv1d(hidden_channels, embedding_dim,
                                  kernel_size=1, bias=True)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.in_proj(x)
        x = self.blocks(x)
        x = self.out_proj(x)
        return x.transpose(1, 2)       # (B, T, D)


# ---------------------------------------------------------------------------
# EMA Vector Quantizer  (unchanged)
# ---------------------------------------------------------------------------

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int,
                 commitment_cost: float = 0.25,
                 decay: float = 0.95, epsilon: float = 1e-5,
                 dead_threshold: float = 1.0):
        super().__init__()
        self.num_embeddings  = num_embeddings
        self.embedding_dim   = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay           = decay
        self.epsilon         = epsilon
        self.dead_threshold  = dead_threshold

        embed = torch.randn(num_embeddings, embedding_dim)
        self.register_buffer("embedding",        embed)
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_embed_sum",    embed.clone())

    def forward(self, z):
        flat_z = z.reshape(-1, self.embedding_dim)

        dist = (
            flat_z.pow(2).sum(1, keepdim=True)
            + self.embedding.pow(2).sum(1)
            - 2 * flat_z @ self.embedding.t()
        )
        idx      = dist.argmin(1)
        z_q_flat = self.embedding[idx]
        z_q      = z_q_flat.view(z.shape)

        enc_cpu = F.one_hot(idx.cpu(), self.num_embeddings).float()

        if self.training:
            enc_gpu = enc_cpu.to(flat_z.device)
            self.ema_cluster_size.mul_(self.decay).add_(
                enc_gpu.sum(0), alpha=1 - self.decay)
            self.ema_embed_sum.mul_(self.decay).add_(
                enc_gpu.t() @ flat_z.detach(), alpha=1 - self.decay)

            n        = self.ema_cluster_size.sum()
            smoothed = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon) * n
            )
            self.embedding.copy_(self.ema_embed_sum / smoothed.unsqueeze(1))

            dead = (self.ema_cluster_size < self.dead_threshold
                    ).nonzero(as_tuple=True)[0]
            if len(dead) > 0:
                rand_idx = torch.randint(0, flat_z.size(0), (len(dead),),
                                         device=flat_z.device)
                new_vecs = flat_z[rand_idx].detach()
                self.embedding[dead]        = new_vecs
                self.ema_cluster_size[dead] = self.dead_threshold
                # CRITICAL: reset ema_embed_sum to match new embedding,
                # otherwise the next EMA update overwrites the restart
                self.ema_embed_sum[dead]    = new_vecs * self.dead_threshold

        vq_loss = self.commitment_cost * F.mse_loss(z, z_q.detach())
        z_q_st  = z + (z_q - z).detach()

        avg = enc_cpu.mean(0)
        pp  = (-(avg * (avg + 1e-10).log()).sum()).exp()

        return z_q_st, vq_loss, pp


# ---------------------------------------------------------------------------
# Decoder — with per-step kinematic input
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    GRU decoder with 4-part input at every timestep:
        z_q[t]       — VQ code for this step            (embedding_dim)
        PE[t]        — sinusoidal position encoding     (embedding_dim)
        anchor_proj  — projected absolute start point   (embedding_dim)
        kin_proj[t]  — projected speed+heading at t     (embedding_dim)

    The kinematic input is the key addition over the previous version.
    The GRU now knows the vessel's speed and heading at every step, so
    it cannot produce a straight line when the heading says the vessel
    is turning, and cannot stall when the vessel is moving fast.
    """
    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 512,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers
        self.embedding_dim = embedding_dim

        self.pe = PositionalEncoding(embedding_dim)

        self.anchor_proj = nn.Sequential(
            nn.Linear(2, embedding_dim, bias=True),
            nn.GELU(),
        )
        nn.init.normal_(self.anchor_proj[0].weight, std=0.01)
        nn.init.zeros_(self.anchor_proj[0].bias)

        # per-step kinematic projection: (speed, heading) → embedding_dim
        self.kin_proj = nn.Sequential(
            nn.Linear(2, embedding_dim, bias=True),
            nn.GELU(),
        )
        nn.init.normal_(self.kin_proj[0].weight, std=0.01)
        nn.init.zeros_(self.kin_proj[0].bias)

        self.z_to_h0 = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim * num_layers),
            nn.Tanh(),
        )

        self.gru = nn.GRU(
            input_size=embedding_dim * 4,   # z_q + PE + anchor + kin
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(self, z_q, anchor, speed_heading):
        """
        z_q           : (B, T, D)
        anchor        : (B, 2)     normalized absolute first point
        speed_heading : (B, T, 2)  normalized [speed, heading] at each step
        """
        B, T, D = z_q.shape

        z_mean = z_q.mean(dim=1)
        h0     = self.z_to_h0(z_mean)
        h0     = h0.view(B, self.num_layers, self.hidden_dim)
        h0     = h0.permute(1, 0, 2).contiguous()

        pe_inp      = self.pe(T, z_q.device).expand(B, -1, -1)   # (B, T, D)
        anchor_proj = self.anchor_proj(anchor)                     # (B, D)
        anchor_bc   = anchor_proj.unsqueeze(1).expand(-1, T, -1)  # (B, T, D)
        # Scale kin by 0.1: starts as small correction, not primary drive.
        # Without this, dir_loss grows kin_proj too fast, causing overshooting.
        kin         = self.kin_proj(speed_heading) * 0.1           # (B, T, D)

        inp    = torch.cat([z_q, pe_inp, anchor_bc, kin], dim=-1)  # (B, T, 4D)
        out, _ = self.gru(inp, h0)
        return self.out_proj(out)                                   # (B, T, 2)


# ---------------------------------------------------------------------------
# Classifier  (unchanged)
# ---------------------------------------------------------------------------

class ClassifierHead(nn.Module):
    def __init__(self, embedding_dim: int = 128, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, z_q):
        return self.fc(z_q.mean(dim=1))


# ---------------------------------------------------------------------------
# VQ-VAE
# ---------------------------------------------------------------------------

class VQVAE(nn.Module):
    def __init__(self, in_channels: int = 5, embedding_dim: int = 128,
                 num_embeddings: int = 512, num_classes: int = 2,
                 hidden_channels: int = 256, commitment_cost: float = 0.25,
                 dead_threshold: float = 1.0, **kwargs):
        super().__init__()
        self.encoder    = Encoder(in_channels, embedding_dim, hidden_channels)
        self.pre_vq_ln  = nn.LayerNorm(embedding_dim)
        self.vq         = VectorQuantizer(num_embeddings, embedding_dim,
                                          commitment_cost,
                                          dead_threshold=dead_threshold)
        self.decoder    = Decoder(embedding_dim, hidden_dim=512, num_layers=2)
        self.classifier = ClassifierHead(embedding_dim, num_classes)

    def forward(self, x):
        """
        x : (B, T, 5)  [lat_norm, lon_norm, speed_norm, heading_norm, turn_rate_norm]

        Returns
        -------
        recon_rel : (B, T, 2)   relative positions from anchor
        recon_abs : (B, T, 2)   absolute lat/lon
        z_q       : (B, T, D)
        vq_loss   : scalar
        logits    : (B, C)
        pp        : scalar
        """
        anchor  = x[:, 0:1, :2]                          # (B, 1, 2)
        x_rel   = x.clone()
        x_rel[:, :, :2] = x[:, :, :2] - anchor           # zero-mean positions

        z_e              = self.encoder(x_rel)
        z_e              = self.pre_vq_ln(z_e)
        z_q, vq_loss, pp = self.vq(z_e)

        speed_heading = x[:, :, 2:4]                      # (B, T, 2)
        recon_rel     = self.decoder(z_q,
                                     anchor.squeeze(1),
                                     speed_heading)
        recon_abs     = recon_rel + anchor

        logits = self.classifier(z_q)

        return recon_rel, recon_abs, z_q, vq_loss, logits, pp

    def encode(self, x):
        anchor  = x[:, 0:1, :2]
        x_rel   = x.clone()
        x_rel[:, :, :2] = x[:, :, :2] - anchor
        z_e       = self.encoder(x_rel)
        z_e       = self.pre_vq_ln(z_e)
        z_q, _, _ = self.vq(z_e)
        return z_q