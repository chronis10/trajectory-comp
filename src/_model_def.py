"""
src/_model_def.py
=================
All neural network components for the AIS trajectory VQ-VAE.

Architecture overview
---------------------
Input  : (B, T, 5)  normalised [lat, lon, speed, heading, turn_rate]
Encoder: dilated Conv1D stack → (B, T, D)
VQ     : EMA vector quantiser with dead-code restart → discrete indices
Decoder: GRU with kinematic conditioning → (B, T, 2) relative positions
Head   : mean-pool → MLP classifier → (B, num_classes)

Component registries
--------------------
ENCODER_REGISTRY, DECODER_REGISTRY, QUANTIZER_REGISTRY map the string
keys in config.yaml (encoder_type / decoder_type / quantizer_type) to
constructor callables.  To add a new variant, implement its class here
and register it — no other file needs to change.

References
----------
[VQ-VAE]  van den Oord et al., NeurIPS 2017
[WaveNet] van den Oord et al., arXiv 1609.03499
[ResNet]  He et al., CVPR 2016
[GRU]     Cho et al., EMNLP 2014
[PE]      Vaswani et al., NeurIPS 2017
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Positional Encoding
# =============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need".

    Provides an explicit timestep signal because the GRU hidden state
    drifts over 512 steps and can lose track of its position in the sequence.
    Stored as a buffer (not a parameter) so it is never updated by the
    optimiser but moves with the model across devices.
    """

    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, T: int, device: torch.device) -> torch.Tensor:
        return self.pe[:, :T, :].to(device)  # (1, T, d_model)


# =============================================================================
# Encoder components
# =============================================================================

class DilatedResBlock(nn.Module):
    """
    One block of the WaveNet-style dilated residual conv stack.

    Two dilated Conv1d layers with the same dilation d, batch norm,
    GELU activations, and a residual skip connection.  The padding is
    set to d so the output length equals the input length regardless of d.

    Stacking blocks with d in {1, 2, 4, 8, 16} gives each timestep a
    receptive field of approximately 253 steps while keeping the
    computation O(T) rather than O(T²) as self-attention would require.
    """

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) — residual keeps shape identical
        return self.act(x + self.conv(x))


class DilatedConvEncoder(nn.Module):
    """
    Dilated Conv1D encoder: (B, T, in_channels) → (B, T, embedding_dim).

    Structure:
        in_proj  : 1×1 Conv1d expanding in_channels → hidden_channels
        5 blocks : DilatedResBlock with dilations [1, 2, 4, 8, 16]
        out_proj : 1×1 Conv1d projecting hidden_channels → embedding_dim

    The 1×1 convolutions are pointwise projections (no temporal mixing),
    keeping the role of each component clear:
        - in_proj / out_proj : channel dimension changes
        - DilatedResBlocks   : temporal context aggregation
    """

    DILATIONS = [1, 2, 4, 8, 16]

    def __init__(
        self,
        in_channels:     int = 5,
        embedding_dim:   int = 128,
        hidden_channels: int = 256,
        dropout:         float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Conv1d(
            in_channels, hidden_channels, kernel_size=1, bias=False
        )
        self.blocks = nn.Sequential(*[
            DilatedResBlock(hidden_channels, d, dropout)
            for d in self.DILATIONS
        ])
        self.out_proj = nn.Conv1d(
            hidden_channels, embedding_dim, kernel_size=1, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d expects (B, C, T) — transpose in and back out
        x = x.transpose(1, 2)   # (B, in_channels, T)
        x = self.in_proj(x)     # (B, hidden_channels, T)
        x = self.blocks(x)      # (B, hidden_channels, T)
        x = self.out_proj(x)    # (B, embedding_dim, T)
        return x.transpose(1, 2)  # (B, T, embedding_dim)


ENCODER_REGISTRY: dict[str, Callable] = {
    "dilated_conv": DilatedConvEncoder,
}


# =============================================================================
# Vector Quantizer
# =============================================================================

class EMAVectorQuantizer(nn.Module):
    """
    EMA vector quantiser with dead-code restart (van den Oord et al. 2017).

    Why EMA instead of gradient-based codebook updates
    ---------------------------------------------------
    The gradient-based approach uses two MSE terms that pull the encoder
    and codebook in opposite directions simultaneously.  On this imbalanced
    dataset (95% fishing) only 16 of 512 codes were active by epoch 40 —
    the minority class never produced enough gradients to claim its own codes.

    EMA decouples codebook learning from encoder learning:
        - The codebook is updated by exponential moving average, not by
          backpropagation.  It tracks the centroid of the encoder outputs
          assigned to each code, like a soft k-means step.
        - Only the encoder sees a gradient, via the commitment loss:
              L_commit = β * MSE(z_e, z_q^{stop-grad})
          This pulls the encoder outputs toward the nearest codebook entry
          without moving the codebook at all.

    The codebook therefore tracks the encoder rather than fighting it,
    reaching 511/512 active codes under identical conditions where the
    gradient-based approach collapsed to 16/512.

    Dead-code restart
    -----------------
    On imbalanced data, minority-class codes decay toward zero cluster size
    and become permanently unused.  Any code with EMA cluster size < δ
    (dead_threshold) is re-initialised to a randomly chosen encoder output
    from the current batch, and its EMA accumulators are reset to match.
    Without the accumulator reset the next EMA update would immediately
    overwrite the restart with decayed statistics.

    Straight-through estimator
    --------------------------
    Quantisation is not differentiable.  The straight-through estimator
    copies gradients from z_q back to z_e as if the argmin did not exist:
        z_q^st = z_e + (z_q - z_e).stop_grad()
    """

    def __init__(
        self,
        num_embeddings:  int   = 512,
        embedding_dim:   int   = 128,
        commitment_cost: float = 0.25,
        decay:           float = 0.95,
        epsilon:         float = 1e-5,
        dead_threshold:  float = 1.0,
    ):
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

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        z : (B, T, D)  encoder output after LayerNorm

        Returns
        -------
        z_q_st : (B, T, D)  quantised output via straight-through estimator
        vq_loss: scalar     commitment loss only (codebook updated by EMA)
        pp     : scalar     codebook perplexity (effective codes used)
        """
        flat_z = z.reshape(-1, self.embedding_dim)  # (B*T, D)

        # Euclidean distance to each codebook entry, expanded without loops:
        #   ||z - e||² = ||z||² + ||e||² - 2 z·eᵀ
        dist = (
            flat_z.pow(2).sum(1, keepdim=True)
            + self.embedding.pow(2).sum(1)
            - 2 * flat_z @ self.embedding.t()
        )

        idx      = dist.argmin(1)                   # (B*T,)
        z_q_flat = self.embedding[idx]              # (B*T, D)
        z_q      = z_q_flat.view(z.shape)           # (B, T, D)

        # One-hot assignment matrix — kept on CPU to avoid GPU↔CPU sync
        # inside the EMA update (only needed for scatter-add, not gradients)
        enc_cpu = F.one_hot(idx.cpu(), self.num_embeddings).float()

        if self.training:
            enc_gpu = enc_cpu.to(flat_z.device)

            # EMA cluster size: running count of assignments per code
            self.ema_cluster_size.mul_(self.decay).add_(
                enc_gpu.sum(0), alpha=1 - self.decay
            )

            # EMA embedding sum: running centroid numerator per code
            self.ema_embed_sum.mul_(self.decay).add_(
                enc_gpu.t() @ flat_z.detach(), alpha=1 - self.decay
            )

            # Laplace-smoothed normalisation avoids division-by-zero on
            # codes that have never been assigned
            n = self.ema_cluster_size.sum()
            smoothed = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon) * n
            )
            self.embedding.copy_(self.ema_embed_sum / smoothed.unsqueeze(1))

            # Dead-code restart: reinitialise unused codes from the current
            # batch so the minority class can claim codebook entries
            dead = (self.ema_cluster_size < self.dead_threshold).nonzero(
                as_tuple=True
            )[0]
            if len(dead) > 0:
                rand_idx = torch.randint(
                    0, flat_z.size(0), (len(dead),), device=flat_z.device
                )
                new_vecs = flat_z[rand_idx].detach()
                self.embedding[dead]        = new_vecs
                self.ema_cluster_size[dead] = self.dead_threshold
                # Reset the accumulator to match the new embedding so the
                # very next EMA step does not immediately overwrite the restart
                self.ema_embed_sum[dead]    = new_vecs * self.dead_threshold

        # Commitment loss: moves the encoder toward the codebook.
        # The codebook itself receives no gradient (z_q is detached).
        vq_loss = self.commitment_cost * F.mse_loss(z, z_q.detach())

        # Straight-through: encoder gets the reconstruction gradient,
        # the discrete hop z_e → z_q is transparent to backprop
        z_q_st = z + (z_q - z).detach()

        # Perplexity: exp(H) of the per-batch code distribution.
        # Equals the effective number of codes used; max is num_embeddings.
        avg = enc_cpu.mean(0)
        pp  = (-(avg * (avg + 1e-10).log()).sum()).exp()

        return z_q_st, vq_loss, pp


# Quantizer registry
QUANTIZER_REGISTRY: dict[str, Callable] = {
    "ema": EMAVectorQuantizer,
}


# =============================================================================
# Decoder
# =============================================================================

class GRUDecoder(nn.Module):
    """
    Two-layer GRU decoder with kinematic conditioning.

    Why a recurrent decoder
    -----------------------
    Trajectory reconstruction is a sequential integration problem: the
    position at step t depends on all prior displacements.  The baseline
    convolutional decoder processed each timestep independently (no hidden
    state), producing incoherent jitter because it could not accumulate
    displacement.  The GRU maintains a persistent hidden state across the
    512-step sequence, allowing it to integrate displacement correctly.

    Four-part input at every timestep
    ----------------------------------
    At each step t the GRU receives a 512-dim vector formed by concatenating:

    1. z_q[t]       (embedding_dim)  — VQ code: what the vessel was doing
    2. PE[t]        (embedding_dim)  — sinusoidal position in the sequence
    3. anchor_proj  (embedding_dim)  — projected absolute start-of-window GPS
    4. kin_proj[t]  (embedding_dim)  — projected (speed, heading) at step t

    The kinematic conditioning (4) is the most critical: without it the
    decoder has no direct knowledge of vessel speed or heading at each step
    and produces straight lines regardless of observed turns.

    The positional encoding (2) compensates for hidden-state drift over
    512 steps — without it the GRU loses track of its position in the sequence.

    The anchor (3) lets the decoder reconstruct absolute coordinates without
    encoding geographic position in the codebook.  The codebook therefore
    captures motion shape, not location, so two vessels executing the same
    fishing pattern in different waters share the same codes.

    Initial hidden state
    --------------------
    h₀ = tanh(W · mean_t(z_q[t]))

    The mean-pooled codebook output gives the decoder a global summary of
    the whole trajectory before generating any step, rather than starting
    from zeros and relying purely on the step-level inputs.
    """

    def __init__(
        self,
        embedding_dim: int   = 128,
        hidden_dim:    int   = 512,
        num_layers:    int   = 2,
        dropout:       float = 0.1,
    ):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers
        self.embedding_dim = embedding_dim

        self.pe = PositionalEncoding(embedding_dim)

        # Projects the absolute start-of-window GPS point to embedding space.
        # Small init std so the anchor contribution starts near zero and
        # grows only as training demands it.
        self.anchor_proj = nn.Sequential(
            nn.Linear(2, embedding_dim, bias=True),
            nn.GELU(),
        )
        nn.init.normal_(self.anchor_proj[0].weight, std=0.01)
        nn.init.zeros_(self.anchor_proj[0].bias)

        # Projects per-step (speed, heading) to embedding space.
        # Same small init for the same reason.
        self.kin_proj = nn.Sequential(
            nn.Linear(2, embedding_dim, bias=True),
            nn.GELU(),
        )
        nn.init.normal_(self.kin_proj[0].weight, std=0.01)
        nn.init.zeros_(self.kin_proj[0].bias)

        # Maps mean-pooled z_q to the GRU initial hidden state
        self.z_to_h0 = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim * num_layers),
            nn.Tanh(),
        )

        # 4×embedding_dim input because four signals are concatenated
        self.gru = nn.GRU(
            input_size=embedding_dim * 4,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Project GRU output to 2D relative displacement (Δlat, Δlon)
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        z_q:           torch.Tensor,  # (B, T, D)
        anchor:        torch.Tensor,  # (B, 2)   normalised absolute first point
        speed_heading: torch.Tensor,  # (B, T, 2) normalised [speed, heading]
    ) -> torch.Tensor:
        B, T, D = z_q.shape

        # Build initial hidden state from global trajectory summary
        z_mean = z_q.mean(dim=1)                              # (B, D)
        h0     = self.z_to_h0(z_mean)                        # (B, hidden * layers)
        h0     = h0.view(B, self.num_layers, self.hidden_dim)
        h0     = h0.permute(1, 0, 2).contiguous()            # (layers, B, hidden)

        pe_inp      = self.pe(T, z_q.device).expand(B, -1, -1)    # (B, T, D)
        anchor_proj = self.anchor_proj(anchor)                     # (B, D)
        anchor_bc   = anchor_proj.unsqueeze(1).expand(-1, T, -1)   # (B, T, D)
        kin         = self.kin_proj(speed_heading)                 # (B, T, D)

        inp    = torch.cat([z_q, pe_inp, anchor_bc, kin], dim=-1)  # (B, T, 4D)
        out, _ = self.gru(inp, h0)                                 # (B, T, hidden)
        return self.out_proj(out)                                   # (B, T, 2)


# Decoder registry
DECODER_REGISTRY: dict[str, Callable] = {
    "gru": GRUDecoder,
}


# =============================================================================
# Classifier
# =============================================================================

class ClassifierHead(nn.Module):
    """
    Two-layer MLP that classifies from the mean-pooled quantised representation.

    The classifier operates on 512 discrete codebook indices per trajectory,
    not on the raw 5-feature signal.  Its purpose is to verify that the
    compressed representation preserves enough semantic information to
    distinguish fishing from sailing — the baselines receive the raw signal
    but cannot reconstruct the trajectory.

    The classification loss is introduced with a warmup schedule (see
    training config) to avoid collapsing the codebook to class-discriminative
    features before reconstruction quality has stabilised.
    """

    def __init__(
        self,
        embedding_dim: int   = 128,
        num_classes:   int   = 2,
        dropout:       float = 0.3,
    ):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        # z_q: (B, T, D) → mean-pool over time → (B, D) → logits (B, C)
        return self.fc(z_q.mean(dim=1))


# =============================================================================
# Full VQ-VAE model
# =============================================================================

class VQVAE(nn.Module):
    """
    Full VQ-VAE for AIS trajectory compression and classification.

    Forward pass
    ------------
    x (B, T, 5)
        → coordinate decoupling: x_rel = x - x[0] for lat/lon
        → Encoder → (B, T, D)
        → LayerNorm
        → VectorQuantizer → z_q (B, T, D), vq_loss, perplexity
        → GRU Decoder → recon_rel (B, T, 2),  recon_abs = recon_rel + x[0]
        → ClassifierHead → logits (B, C)

    Coordinate decoupling
    ---------------------
    The anchor (first GPS point of each window) is subtracted from all
    positions before encoding.  This forces the encoder to represent motion
    shape rather than geographic location: two vessels executing the same
    fishing pattern in different waters produce identical encoder inputs and
    are assigned the same codebook entries.  The anchor is stored and added
    back by the decoder to recover absolute coordinates.

    Component selection
    -------------------
    Encoder, quantizer, and decoder are resolved from the registries above
    using the `encoder_type`, `quantizer_type`, and `decoder_type` kwargs.
    Pass these from the config to swap components without touching this class.
    """

    def __init__(
        self,
        in_channels:      int   = 5,
        embedding_dim:    int   = 128,
        num_embeddings:   int   = 512,
        num_classes:      int   = 2,
        hidden_channels:  int   = 256,
        commitment_cost:  float = 0.25,
        dead_threshold:   float = 1.0,
        encoder_type:     str   = "dilated_conv",
        decoder_type:     str   = "gru",
        quantizer_type:   str   = "ema",
        decoder_kwargs:   dict  | None = None,
        **kwargs,
    ):
        super().__init__()

        encoder_cls    = ENCODER_REGISTRY[encoder_type]
        decoder_cls    = DECODER_REGISTRY[decoder_type]
        quantizer_cls  = QUANTIZER_REGISTRY[quantizer_type]

        self.encoder   = encoder_cls(
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            hidden_channels=hidden_channels,
        )
        self.pre_vq_ln = nn.LayerNorm(embedding_dim)
        self.vq        = quantizer_cls(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            commitment_cost=commitment_cost,
            dead_threshold=dead_threshold,
        )

        dec_kw = decoder_kwargs or {}
        self.decoder = decoder_cls(embedding_dim=embedding_dim, **dec_kw)

        self.classifier = ClassifierHead(embedding_dim, num_classes)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[
        torch.Tensor,  # recon_rel  (B, T, 2)
        torch.Tensor,  # recon_abs  (B, T, 2)
        torch.Tensor,  # z_q        (B, T, D)
        torch.Tensor,  # vq_loss    scalar
        torch.Tensor,  # logits     (B, C)
        torch.Tensor,  # perplexity scalar
    ]:
        anchor  = x[:, 0:1, :2]                         # (B, 1, 2)
        x_rel   = x.clone()
        x_rel[:, :, :2] = x[:, :, :2] - anchor          # zero-mean positions

        z_e              = self.encoder(x_rel)
        z_e              = self.pre_vq_ln(z_e)
        z_q, vq_loss, pp = self.vq(z_e)

        speed_heading = x[:, :, 2:4]                    # (B, T, 2)
        recon_rel     = self.decoder(
            z_q, anchor.squeeze(1), speed_heading
        )
        recon_abs = recon_rel + anchor

        logits = self.classifier(z_q)

        return recon_rel, recon_abs, z_q, vq_loss, logits, pp

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode x to quantised embeddings without decoding.
        Used by the codebook diagnostic and reconstruction scripts.
        """
        anchor  = x[:, 0:1, :2]
        x_rel   = x.clone()
        x_rel[:, :, :2] = x[:, :, :2] - anchor
        z_e       = self.encoder(x_rel)
        z_e       = self.pre_vq_ln(z_e)
        z_q, _, _ = self.vq(z_e)
        return z_q