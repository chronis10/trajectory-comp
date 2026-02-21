"""
traj_clas.py
------------
Evaluates the classifier head that was jointly trained inside TrajectoryVQVAE.

No separate classifier training needed — the head was already trained
in train_traj.py alongside the reconstruction objective.

This script:
  1. Loads the jointly-trained VQ-VAE
  2. Runs the test set through it
  3. Reports F1 score and confusion matrix

Usage:
  # Evaluate on synthetic data
  python traj_clas.py

  # Evaluate on real AIS data
  python traj_clas.py --real
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader, random_split

from traj_gen import FishingTrajectoryDataset, TrajectoryDataset
from traj_vq import TrajectoryVQVAE


def evaluate(use_real_data: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Dataset ───────────────────────────────────────────────────────────────
    if use_real_data:
        full_dataset = FishingTrajectoryDataset(
            pickle_path="data/processed/trajectories.pkl",
            window_sizes=[64],
        )
        num_classes = full_dataset.num_classes
        label_names = ["non-fishing", "fishing"]
    else:
        full_dataset = TrajectoryDataset(
            num_trajectories=50_000,
            trajectory_length=512,
            window_sizes=[64],
            abnormal_prob=0.3,
        )
        num_classes = len(full_dataset.pattern_to_label)
        label_names = list(full_dataset.pattern_to_label.keys())

    train_size = int(0.8 * len(full_dataset))
    test_size  = len(full_dataset) - train_size
    _, test_dataset = random_split(full_dataset, [train_size, test_size])
    test_loader = DataLoader(test_dataset, batch_size=32)

    # ── Load jointly-trained model ────────────────────────────────────────────
    # Load checkpoint — contains both weights and the config used during training.
    # This avoids architecture mismatch if e.g. num_classes differs between runs.
    checkpoint = torch.load("better_trajectory_seq_vqvae.pth", map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        ckpt_num_classes = checkpoint.get("num_classes", num_classes)
        ckpt_embedding_dim = checkpoint.get("embedding_dim", 128)
        ckpt_num_embeddings = checkpoint.get("num_embeddings", 1024)
        ckpt_input_dim = checkpoint.get("input_dim", 5)
        state_dict = checkpoint["state_dict"]
    else:
        # Legacy checkpoint: plain state_dict, infer num_classes from weight shape
        state_dict = checkpoint
        ckpt_num_classes = state_dict["classifier_head.classifier.3.weight"].shape[0]
        ckpt_embedding_dim = 128
        ckpt_num_embeddings = 1024
        ckpt_input_dim = 5

    if ckpt_num_classes != num_classes:
        print(f"  Note: checkpoint has {ckpt_num_classes} classes, "
              f"dataset has {num_classes}. Using checkpoint value.")
        num_classes = ckpt_num_classes
        if use_real_data:
            label_names = [str(i) for i in range(num_classes)]

    model = TrajectoryVQVAE(
        input_dim=ckpt_input_dim,
        embedding_dim=ckpt_embedding_dim,
        num_embeddings=ckpt_num_embeddings,
        commitment_cost=0.5,
        num_classes=num_classes,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_true, y_pred = [], []

    with torch.no_grad():
        for windows, _, labels in test_loader:
            x      = windows[-1].to(device)
            labels = labels.to(device)

            _, _, logits = model(x)
            preds = logits.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # ── Metrics ───────────────────────────────────────────────────────────────
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"\nF1 Score (macro) on test set: {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)

    os.makedirs("output", exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized,
                                  display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix.png")
    plt.close()

    print("Confusion matrix saved to output/confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Evaluate on real AIS fishing data")
    args = parser.parse_args()
    evaluate(use_real_data=args.real)