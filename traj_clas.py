import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from collections import defaultdict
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
    def __init__(self, ais_dataset):
        self.ais_dataset      = ais_dataset
        self.pattern_to_label = ais_dataset.pattern_to_label

    def __len__(self):
        return len(self.ais_dataset)

    def __getitem__(self, idx):
        traj, label = self.ais_dataset[idx]
        return ([traj], "", torch.tensor(label, dtype=torch.long))


def stratified_split(dataset, train_ratio=0.8, seed=42):
    """Split preserving class proportions in both train and test sets."""
    rng           = np.random.default_rng(seed)
    class_indices = defaultdict(list)

    for i in range(len(dataset)):
        _, label = dataset.ais_dataset[i]
        class_indices[label].append(i)

    train_idx, test_idx = [], []
    for label, indices in class_indices.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        n_train = max(1, int(len(indices) * train_ratio))
        train_idx.extend(indices[:n_train].tolist())
        test_idx.extend(indices[n_train:].tolist())

    return train_idx, test_idx


def train_classifier(csv_paths, num_classes=9, no_compression=False,
                     output_name="results", epochs=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    from ais_dataset import AISDataset
    from torch.utils.data import ConcatDataset

    all_datasets = []
    for csv_path in csv_paths:
        if os.path.exists(csv_path):
            ds = AISDataset(csv_path, window_size=64, num_classes=num_classes)
            all_datasets.append(AISDatasetWrapper(ds))
        else:
            print(f"  Warning: {csv_path} not found, skipping")

    if not all_datasets:
        raise FileNotFoundError("No CSV files found.")

    if len(all_datasets) == 1:
        full_dataset = all_datasets[0]
    else:
        combined = ConcatDataset(all_datasets)
        combined.pattern_to_label = all_datasets[0].pattern_to_label
        combined.ais_dataset      = type('obj', (object,), {
            '__getitem__': lambda self, i: all_datasets[0].ais_dataset[i]
                           if i < len(all_datasets[0])
                           else all_datasets[1].ais_dataset[i - len(all_datasets[0])]
        })()
        full_dataset = combined

        class CombinedWrapper:
            def __init__(self, datasets):
                self.datasets         = datasets
                self.pattern_to_label = datasets[0].pattern_to_label
                self._len             = sum(len(d) for d in datasets)
                # build flat label list for stratified split
                self._labels = []
                for d in datasets:
                    for i in range(len(d.ais_dataset)):
                        _, lbl = d.ais_dataset[i]
                        self._labels.append(lbl)

            def __len__(self):
                return self._len

            def __getitem__(self, idx):
                for d in self.datasets:
                    if idx < len(d):
                        return d[idx]
                    idx -= len(d)
                raise IndexError("index out of range")

        full_dataset = CombinedWrapper(all_datasets)

    label_names        = list(full_dataset.pattern_to_label.keys())
    num_classes_actual = len(label_names)
    print(f"  Total windows across all datasets: {len(full_dataset):,}")
    print(f"  Classes: {label_names}")

    rng           = np.random.default_rng(42)
    class_indices = defaultdict(list)
    for i in range(len(full_dataset)):
        lbl = full_dataset._labels[i]
        class_indices[lbl].append(i)

    train_idx, test_idx = [], []
    for lbl, indices in class_indices.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        n_train = max(1, int(len(indices) * 0.8))
        train_idx.extend(indices[:n_train].tolist())
        test_idx.extend(indices[n_train:].tolist())

    train_dataset = Subset(full_dataset, train_idx)
    test_dataset  = Subset(full_dataset, test_idx)

    print(f"  Train: {len(train_dataset):,} | Test: {len(test_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False, num_workers=0)

    vqvae = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024).to(device)
    vqvae.load_state_dict(torch.load("trajectory_seq_vqvae.pth", map_location=device))
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad = False

    classifier = TinyCNNClassifier(input_dim=128, num_classes=num_classes_actual).to(device)
    optimizer  = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion  = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        classifier.train()
        total_loss = 0
        for windows, _desc, labels in train_loader:
            x      = windows[-1].to(device)
            labels = labels.to(device)

            with torch.no_grad():
                z = vqvae.encoder(x)
                z = F.normalize(z, dim=-1)
                if not no_compression:
                    z, _ = vqvae.quantizer(z)

            logits = classifier(z)
            loss   = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  avg_loss={total_loss/len(train_loader):.4f}  lr={scheduler.get_last_lr()[0]:.5f}")

    classifier.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for windows, _desc, labels in test_loader:
            x      = windows[-1].to(device)
            labels = labels.to(device)
            z      = vqvae.encoder(x)
            z      = F.normalize(z, dim=-1)
            if not no_compression:
                z, _ = vqvae.quantizer(z)
            preds  = torch.argmax(classifier(z), dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"\n  F1 Score (macro): {f1:.4f}")

    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, name in enumerate(label_names):
        print(f"    {name:12s}: {f1_per[i]:.4f}")

    cm      = confusion_matrix(y_true, y_pred, labels=list(range(num_classes_actual)))
    cm_norm = cm.astype(np.float32) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    os.makedirs("output", exist_ok=True)
    mode = "original" if no_compression else "compressed"

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(cmap="Blues", values_format=".1%", ax=ax)
    ax.set_title(f"{output_name} — {mode}")
    plt.tight_layout()
    plt.savefig(f"output/{output_name}_{mode}_confusion.png", dpi=120)
    plt.close()

    dataset_tag = output_name.split('_')[0] if '_' in output_name else output_name
    results = {
        "dataset":          dataset_tag,
        "num_classes":      num_classes_actual,
        "compressed":       not no_compression,
        "f1_score":         float(f1),
        "f1_per_class":     {name: float(f1_per[i]) for i, name in enumerate(label_names)},
        "confusion_matrix": cm.tolist(),
    }
    json_path = f"output/{output_name}_{mode}_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets",       nargs="+", required=True,
                        help="One or more AIS CSV paths")
    parser.add_argument("--num-classes",    type=int,  default=9)
    parser.add_argument("--no-compression", action="store_true")
    parser.add_argument("--output-name",    default="results")
    parser.add_argument("--epochs",         type=int,  default=50)
    args = parser.parse_args()

    train_classifier(
        csv_paths      = args.datasets,
        num_classes    = args.num_classes,
        no_compression = args.no_compression,
        output_name    = args.output_name,
        epochs         = args.epochs,
    )