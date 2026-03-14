"""
train_image_cnn.py
------------------
Trains ResNet-18 on trajectory images for binary classification.
Images are rendered on-the-fly from trajectories.pkl (resampled 512pt).

Usage (from project root):
    python src/recon_image/train_image_cnn.py
    python src/recon_image/train_image_cnn.py --data data/processed/trajectories.pkl
    python src/recon_image/train_image_cnn.py --seed 42 --epochs 50
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))

from datasets_torch import FishingDataset
from get_processed_datasets.traj_to_image import render_trajectory

_ROOT     = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = _ROOT / "trained" / "image_cnn.pth"

EPOCHS     = 50
LR         = 1e-4
BATCH_SIZE = 16
IMAGE_SIZE = 224
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
LOG_EVERY  = 5


# ── dataset ───────────────────────────────────────────────────────────────────

class TrajectoryImageDataset(Dataset):
    """Wraps FishingDataset indices, renders images on-the-fly."""

    def __init__(self, fishing_ds: FishingDataset, indices: list,
                 image_size: int = IMAGE_SIZE, augment: bool = False):
        self.ds         = fishing_ds
        self.indices    = indices
        self.image_size = image_size

        base = [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ]
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                *base,
            ])
        else:
            self.transform = transforms.Compose(base)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx      = self.indices[i]
        features = self.ds.features[idx]           # full trajectory, no windowing
        label    = int(np.array(self.ds.point_labels[idx]).mean() >= 0.5)
        img      = render_trajectory(features, self.image_size)   # (H, W, 3) uint8
        from PIL import Image as PILImage
        img_pil  = PILImage.fromarray(img)
        tensor   = self.transform(img_pil)
        return tensor, label


# ── model ─────────────────────────────────────────────────────────────────────

def build_model(num_classes: int = 2, pretrained: bool = True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model   = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ── train ─────────────────────────────────────────────────────────────────────

def train(data_path: str, seed: int = 0, epochs: int = EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Device : {DEVICE}")
    print(f"Data   : {data_path}")

    full_ds   = FishingDataset(data_path, window_size=64)
    train_idx, test_idx = full_ds.split_by_traj_id(test_frac=0.2, seed=42)

    train_ds = TrajectoryImageDataset(full_ds, list(train_idx), augment=True)
    test_ds  = TrajectoryImageDataset(full_ds, list(test_idx),  augment=False)

    # class weights — derive from window-level labels directly
    train_labels   = [int(np.array(full_ds.point_labels[i]).mean() >= 0.5)
                      for i in train_idx]
    class_counts   = np.bincount(train_labels)
    sample_weights = (1.0 / class_counts.astype(float))[train_labels]
    sampler        = WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(train_ds), replacement=True)
    cw = torch.tensor(
        len(train_labels) / (2 * class_counts.astype(float)),
        dtype=torch.float).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2)

    model     = build_model(num_classes=2, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    print(f"Train: {len(train_ds)}  Test: {len(test_ds)}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = correct = total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(-1) == labels).sum().item()
            total      += len(labels)
        scheduler.step()

        if epoch % LOG_EVERY == 0 or epoch == 1:
            print(f"Epoch {epoch:>3}/{epochs}  "
                  f"loss={total_loss/total:.4f}  "
                  f"train_acc={correct/total*100:.1f}%")

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "num_classes": 2,
        "image_size":  IMAGE_SIZE,
        "data_path":   str(data_path),
        "seed":        seed,
    }, CKPT_PATH)
    print(f"\nCheckpoint saved → {CKPT_PATH}")

    model.eval()
    return model, test_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=str(_ROOT / "data" / "processed" / "trajectories.pkl"))
    parser.add_argument("--seed",   type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    train(data_path=args.data, seed=args.seed, epochs=args.epochs)