import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from traj_gen import TrajectoryDataset
from traj_vq import TrajectoryVQVAE
from models import TinyCNNClassifier
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import json


class AISDatasetWrapper:
    """Wraps AISDataset to match the (windows_list, description, label) format
    expected by the training loop (same as TrajectoryDataset)."""
    def __init__(self, ais_dataset):
        self.ais_dataset = ais_dataset
        self.pattern_to_label = ais_dataset.pattern_to_label

    def __len__(self):
        return len(self.ais_dataset)

    def __getitem__(self, idx):
        traj, label = self.ais_dataset[idx]
        # Return as a one-element list so windows[-1] works identically
        # to how TrajectoryDataset returns multiple window sizes.
        return ([traj], "", torch.tensor(label, dtype=torch.long))


def train_classifier(dataset_path=None, num_classes=3, no_compression=False,
                     output_name="results", epochs=100, max_windows=10000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    if dataset_path:
        from ais_dataset import AISDataset
        # label_trajectories param removed — AISDataset always uses VesselType labels
        ais_dataset = AISDataset(dataset_path, window_size=64,
                                 num_classes=num_classes,
                                 max_windows=max_windows)
        full_dataset = AISDatasetWrapper(ais_dataset)
    else:
        full_dataset = TrajectoryDataset(
            num_trajectories=50_000, trajectory_length=512,
            window_sizes=[64], abnormal_prob=0.3)

    label_names = list(full_dataset.pattern_to_label.keys())
    num_classes_actual = len(label_names)

    # ── Train / test split ───────────────────────────────────────────────────
    n = len(full_dataset)
    if n < 2:
        raise ValueError(f"Dataset too small ({n} windows). "
                         "Check CSV path and vessel type mapping.")

    train_size = max(1, int(0.8 * n))
    test_size  = n - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=min(32, train_size), shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=min(32, test_size))

    # ── VQ-VAE (frozen) ──────────────────────────────────────────────────────
    vqvae = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024).to(device)
    vqvae.load_state_dict(torch.load("trajectory_seq_vqvae.pth", map_location=device))
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad = False

    # ── Classifier ───────────────────────────────────────────────────────────
    classifier = TinyCNNClassifier(input_dim=128, num_classes=num_classes_actual).to(device)
    optimizer  = torch.optim.Adam(classifier.parameters(), lr=2e-4)
    criterion  = nn.CrossEntropyLoss()

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(epochs):
        classifier.train()
        for windows, _desc, labels in train_loader:
            x      = windows[-1].to(device)   # (B, 64, 2)
            labels = labels.to(device)

            with torch.no_grad():
                z = vqvae.encoder(x)           # (B, 64, 128)
                z = F.normalize(z, dim=-1)
                if not no_compression:
                    z, _ = vqvae.quantizer(z)  # quantize → discrete codes

            logits = classifier(z)
            loss   = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    # ── Evaluation ───────────────────────────────────────────────────────────
    classifier.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for windows, _desc, labels in test_loader:
            x      = windows[-1].to(device)
            labels = labels.to(device)

            z = vqvae.encoder(x)
            z = F.normalize(z, dim=-1)
            if not no_compression:
                z, _ = vqvae.quantizer(z)

            preds = torch.argmax(classifier(z), dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"\nF1 Score (macro): {f1:.4f}")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes_actual)))
    cm_norm = cm.astype(np.float32) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    os.makedirs("output", exist_ok=True)
    mode = "original" if no_compression else "compressed"

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(cmap="Blues", values_format=".1%", ax=ax)
    ax.set_title(f"{output_name} — {mode}")
    plt.tight_layout()
    plt.savefig(f"output/{output_name}_{mode}_confusion.png", dpi=120)
    plt.close()

    # ── Save results JSON ────────────────────────────────────────────────────
    dataset_tag = output_name.split('_')[0] if '_' in output_name else output_name
    results = {
        "dataset":          dataset_tag,
        "num_classes":      num_classes_actual,
        "compressed":       not no_compression,
        "f1_score":         float(f1),
        "confusion_matrix": cm.tolist(),
    }
    json_path = f"output/{output_name}_{mode}_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {json_path}")


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",      default=None,
                        help="Path to AIS CSV. Omit to use synthetic TrajectoryDataset.")
    parser.add_argument("--num-classes",  type=int,  default=3)
    parser.add_argument("--no-compression", action="store_true")
    parser.add_argument("--output-name",  default="results")
    parser.add_argument("--epochs",       type=int,  default=100)
    parser.add_argument("--max-windows",  type=int,  default=10000,
                        help="Cap number of trajectory windows per dataset "
                             "(random subsample, seed=42). Default 10000.")
    args = parser.parse_args()

    train_classifier(
        dataset_path   = args.dataset,
        num_classes    = args.num_classes,
        no_compression = args.no_compression,
        output_name    = args.output_name,
        epochs         = args.epochs,
        max_windows    = args.max_windows,
    )