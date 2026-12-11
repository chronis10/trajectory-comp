# AIS Trajectory Compression and Classification — VQ-VAE

This repository contains the experimental code for [*Learning Compressed AIS Trajectories with VQ-VAE for Activity Classification*](https://doi.org/10.1109/MDM71479.2026.00080), published at IEEE MDM 2026. The model uses a vector-quantized variational autoencoder (VQ-VAE) to encode Automatic Identification System (AIS) vessel trajectory windows as 1,024-byte sequences of codebook indices. The compressed representation supports trajectory reconstruction and classification of fishing and sailing activity.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Environment Setup](#environment-setup)
4. [Data Preparation](#data-preparation)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Baselines](#baselines)
8. [Reconstruction Visualisation](#reconstruction-visualisation)
9. [Configuration Reference](#configuration-reference)
10. [Module Reference](#module-reference)
11. [Results Summary](#results-summary)
12. [Citation](#citation)

---

## Project Overview

The model takes raw AIS trajectories (5 features × 512 timesteps per window) and:

- **Compresses** them to 512 `uint16` codebook indices = **1,024 bytes** (vs. 10,240 bytes raw — 10× compression)
- **Reconstructs** the lat/lon path from the compressed representation using a GRU decoder
- **Classifies** vessel activity (fishing / sailing) directly from the compressed indices

Key design decisions:

| Component | Choice | Why |
|---|---|---|
| Encoder | 5-block dilated Conv1D (WaveNet-style) | Multi-scale receptive field (~253 steps), O(T) complexity |
| Quantizer | EMA VQ with dead-code restart | Avoids codebook collapse (16/512 → 511/512 active codes) |
| Decoder | 2-layer GRU with kinematic conditioning | Sequential integration needed for coherent trajectory reconstruction |
| Coordinate system | Anchor-relative (motion shape) | Same fishing pattern anywhere → same codebook entries |

---

## Repository Structure

```
trajectory-comp/
├── config/
│   └── default.yaml          # Single source of truth for all hyperparameters
├── src/
│   ├── _model_def.py          # All neural network components (encoder, VQ, decoder, classifier)
│   ├── config.py              # YAML loader, CLI merge, checkpoint naming
│   ├── train_vqvae.py         # VQ-VAE training loop
│   ├── eval_vqvae.py          # Evaluation against held-out validation set
│   ├── preprocess_to_pkl.py   # Raw AIS CSV → windowed .pkl tensors
│   ├── baseline_bigru.py      # Bidirectional GRU classifier baseline
│   ├── baseline_lstm.py       # Unidirectional LSTM classifier baseline
│   ├── baseline_cnn.py        # Trajectory-image CNN classifier baseline
│   ├── image_reconstruction.py # Visualise original vs reconstructed trajectories
│   └── validate_integrity.py  # Sanity-check train/val split for leakage
├── out/
│   ├── models/               # Saved .pth checkpoints (auto-named)
│   └── pickles/              # Preprocessed .pkl data files
├── recon_images/             # Reconstruction visualisation output
├── requirements.txt
└── README.md
```

---

## Environment Setup

### Option A — conda (recommended)

```bash
conda create -n trajectory-comp python=3.11
conda activate trajectory-comp
pip install -r requirements.txt
```

### Option B — venv

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### Option C — pip (global, not recommended)

```bash
pip install -r requirements.txt
```

### CUDA

The project auto-detects CUDA. If `torch.cuda.is_available()` returns `True`, training runs on GPU automatically. To force CPU:

```yaml
# config/default.yaml
misc:
  device: "cpu"
```

Or override on the CLI: `python train_vqvae.py --device cpu` (if that CLI arg is wired up in your version).

### Verify installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Data Preparation

Raw AIS data (CSV from Kaggle Fishing AIS dataset) must be preprocessed into windowed tensors before training.

```bash
python -m src.preprocess_to_pkl
```

This:
1. Reads raw CSV trajectories
2. Segments each vessel track into contiguous activity runs
3. Discards runs shorter than `data.min_pts` (default 100 GPS points)
4. Applies a sliding window of `data.seq_len = 512` timesteps with `stride_frac = 0.5` (50% overlap)
5. Normalises all 5 features to [0, 1] and saves min/max for de-normalisation
6. Writes `out/pickles/trajectories_fixed.pkl`

The output `.pkl` contains:

```python
{
    "X":        np.ndarray,  # (N, 512, 5) float32 — normalised windows
    "y":        np.ndarray,  # (N,)        int     — class indices
    "labels":   list[str],   # ["sailing", "fishing"]
    "seg_ids":  np.ndarray,  # (N,)        str     — segment identifier per window
    "feat_min": np.ndarray,  # (5,)        float   — per-feature min
    "feat_max": np.ndarray,  # (5,)        float   — per-feature max
}
```

**Validate the split (no data leakage):**

```bash
python src/validate_integrity.py
```

Expected output:
```
SUCCESS: no segment overlap between train and validation.
SUCCESS: no coordinate overlap detected.
```

---

## Training

### Full training run (120 epochs, default config)

```bash
python -m src.train_vqvae
```

### Quick sanity check (15 epochs, 20% of data)

```bash
python -m src.train_vqvae --fast
```

### Medium run (40 epochs, 50% of data)

```bash
python -m src.train_vqvae --normal_speed
```

### You can also include a custom pickle file

```bash
python -m src.train_vqvae --pkl out/data/path.pkl
```

### Custom hyperparameters

Any key in `config/default.yaml` can be overridden on the CLI using dot notation:

```bash
python -m src.train_vqvae \
    --epochs 80 \
    --embedding_dim 256 \
    --num_embeddings 1024 \
    --lambda_phys 2.0
```

### Checkpoint naming

Checkpoints are auto-named to encode every distinguishing hyperparameter, e.g.:

```
out/models/vqvae_ep120_d128_k512_lp1.0_ll0.5_b0.05_0324_2318.pth
```

Fields: `ep{epochs}_d{embedding_dim}_k{num_embeddings}_lp{lambda_phys}_ll{lambda_length}_b{beta_max}_{date}_{time}`

### Training output (per epoch)

```
Ep   TrnLoss  TrnRecon  TrnLen  TrnDir  TrnCls  ValRecon  Perplexity  Active
  1   0.31245   0.00891  25.724  0.4821  0.0000   0.01203      127.3    127
...
```

---

## Evaluation

Evaluate any checkpoint against the held-out validation set (segment-level split, identical to training):

```bash
python -m src.eval_vqvae --pth out/models/vqvae_ep120_d128_k512_lp1.0_ll0.5_b0.05_0324_2318.pth
```

With a custom pkl:

```bash
python -m src.eval_vqvae \
    --pth out/models/vqvae_ep120_...pth \
    --pkl out/pickles/my_data.pkl
```

**Output example:**

```
Confusion matrix (rows=true, cols=pred):
             sailing     fishing
  sailing         83           0
  fishing          4         658

Per-class metrics:
     sailing  acc=100.00%  precision=95.40%  recall=100.00%  F1=97.65%  n=83
     fishing  acc=99.40%  precision=100.00%  recall=99.40%  F1=99.70%  n=662

Overall accuracy : 99.46%
Macro F1         : 98.67%
Weighted F1      : 99.47%
```

---

## Baselines

Three baselines are provided, all trained on the same preprocessed windows with the same segment-level split and seed.

### BiGRU (bidirectional GRU classifier)

```bash
python -m src.baseline_bigru
# Override epochs and hidden dim:
python -m src.baseline_bigru --epochs 40 --hidden_dim 256
```

### LSTM (unidirectional LSTM classifier)

```bash
python -m src.baseline_lstm
python -m src.baseline_lstm --epochs 40 --hidden_dim 256
```

### CNN (trajectory-image classifier)

Each trajectory is rendered as a 64×64 greyscale image (lat/lon path drawn as connected line segments). A three-block Conv2D network classifies the image.

```bash
python -m src.baseline_cnn
python -m src.baseline_cnn --epochs 40 --img_size 128
```

All three baselines:
- Use `WeightedRandomSampler` to handle the 95%/5% class imbalance
- Apply inverse-frequency class weights in cross-entropy
- Use cosine annealing LR schedule
- Save the best validation checkpoint

---

## Reconstruction Visualisation

Generate side-by-side original vs. reconstructed trajectory images:

```bash
# Auto-selects the most recently modified checkpoint:
python src/image_reconstruction.py

# Explicit checkpoint, 400 samples:
python src/image_reconstruction.py \
    --pth out/models/vqvae_ep120_...pth \
    --n_samples 400

# Custom output directory:
python src/image_reconstruction.py \
    --pth out/models/...pth \
    --out recon_images/my_run
```

Images are saved as `{out_dir}/{index:04d}.png`. Each image shows:
- **Left:** original trajectory (steelblue), axes tight around original data
- **Right:** reconstruction (forestgreen), axes tight around reconstructed data, with per-sample MSE in the title

Summary statistics are printed at the end:

```
Overall mean MSE : 0.003247
  [     sailing]  mean MSE=0.004312  n=83
  [     fishing]  mean MSE=0.003118  n=662
```

---

## Configuration Reference

All configuration lives in `config/default.yaml`. Below are the most commonly modified keys.

### `model`

| Key | Default | Description |
|---|---|---|
| `embedding_dim` | 128 | Codebook vector dimensionality |
| `num_embeddings` | 512 | Number of codebook entries |
| `hidden_channels` | 256 | Encoder dilated conv width |
| `vq_decay` | 0.95 | EMA decay for codebook updates |
| `commitment_cost` | 0.25 | Weight β on L_commit |
| `dead_threshold` | 0.5 | EMA cluster size below which a code is restarted |

### `training`

| Key | Default | Description |
|---|---|---|
| `epochs` | 120 | Total training epochs |
| `lr` | 1e-4 | Adam learning rate |
| `lr_min` | 1e-5 | Cosine annealing floor |
| `lambda_phys` | 1.0 | Direction loss weight |
| `lambda_length` | 0.5 | Arc-length loss weight |
| `beta_max` | 0.05 | Max classification loss weight |
| `cls_warmup_start` | 15 | Epoch to begin ramping β |
| `cls_warmup_end` | 40 | Epoch at which β reaches beta_max |
| `grad_clip` | 1.0 | Gradient clipping norm |

### `data`

| Key | Default | Description |
|---|---|---|
| `seq_len` | 512 | Timesteps per window |
| `stride_frac` | 0.5 | Sliding window overlap fraction |
| `min_pts` | 100 | Minimum raw GPS points per segment |

### `split`

| Key | Default | Description |
|---|---|---|
| `val_frac` | 0.2 | Fraction of segments held out for validation |
| `seed` | 42 | RNG seed (controls segment shuffle) |

---

## Module Reference

### `src/_model_def.py`

All neural network components. Key classes:

- **`PositionalEncoding`** — sinusoidal PE buffer, used by the GRU decoder
- **`DilatedResBlock`** — single WaveNet-style dilated residual block (two Conv1d + BN + GELU + skip)
- **`DilatedConvEncoder`** — full encoder: `in_proj → 5×DilatedResBlock → out_proj`
- **`EMAVectorQuantizer`** — EMA codebook update, straight-through estimator, dead-code restart
- **`GRUDecoder`** — 2-layer GRU with anchor projection, sinusoidal PE, and kinematic conditioning
- **`ClassifierHead`** — mean-pool over time → 2-layer MLP
- **`VQVAE`** — full model, wires all components together

Component registries (`ENCODER_REGISTRY`, `DECODER_REGISTRY`, `QUANTIZER_REGISTRY`) map string keys from the config to constructor callables. Add a new variant by implementing it here and registering it — no other file needs to change.

### `src/config.py`

- **`load_config(path)`** — load YAML → nested `SimpleNamespace`
- **`merge_cli(cfg, overrides)`** — apply dot-notation CLI overrides, skipping `None` values
- **`resolve_device(device_str)`** — resolves `"auto"` to `"cuda"` or `"cpu"`
- **`vqvae_checkpoint_name(cfg)`** — builds the auto-named `.pth` filename
- **`baseline_checkpoint_name(cfg, model_name)`** — same for baselines

### `src/train_vqvae.py`

Main training script. Handles:
- Segment-level train/val split
- `WeightedRandomSampler` for class imbalance
- Five-term loss: reconstruction + direction + length + commitment + classification (warmup schedule)
- Per-epoch codebook diagnostics (perplexity, active codes)
- Reconstruction image grids every N epochs

### `src/eval_vqvae.py`

Standalone evaluation. Reproduces the exact same segment split from `seg_ids`, `val_frac`, and `seed` — no state is saved in the checkpoint. As long as the `.pkl` and split parameters match training, the validation windows are identical.

### `src/preprocess_to_pkl.py`

AIS preprocessing pipeline. Outputs a `.pkl` with all windows, labels, segment IDs, and feature normalisation statistics.

### `src/validate_integrity.py`

Checks that train and validation segments are fully disjoint (both at segment ID level and raw coordinate level). Run after preprocessing to confirm no leakage.

---

## Results Summary

| Model | Overall Acc | Sailing Recall | Fishing Recall | Macro F1 |
|---|---|---|---|---|
| BiGRU (40 ep, h=256) | 98.17% | 88.89% | 98.75% | 92.07% |
| LSTM (40 ep, h=256) | 98.17% | 100.00% | 98.05% | 92.78% |
| CNN (40 ep) | 98.43% | 95.56% | 98.61% | 93.46% |
| **VQ-VAE (120 ep)** | **99.46%** | **100.00%** | **99.40%** | **98.67%** |

The VQ-VAE classifier operates on **512 compressed indices per trajectory** (1,024 bytes). The baselines operate on the full 5-feature raw signal and cannot reconstruct the trajectory.

Codebook utilisation at epoch 120: **511/512 active codes (99.8%)**.

Reconstruction MSE at epoch 120: **0.00325** (normalised coordinates).

---

## Citation

If you use this code in your research, please cite the paper.

```bibtex
@inproceedings{chronis2026learning,
  author    = {Chronis, Christos and Chatziargyros, Spyridon and Eirinaki, Magdalini and Tserpes, Konstantinos and Varlamis, Iraklis},
  title     = {Learning Compressed {AIS} Trajectories with {VQ-VAE} for Activity Classification},
  booktitle = {2026 27th IEEE International Conference on Mobile Data Management (MDM)},
  year      = {2026},
  pages     = {483--488},
  publisher = {IEEE},
  doi       = {10.1109/MDM71479.2026.00080}
}
```
