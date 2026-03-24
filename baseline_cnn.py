import argparse
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def segment_split(seg_ids, val_split=0.2, seed=42):
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val = max(1, int(len(unique_segs) * val_split))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


def print_metrics(preds, labels_arr, class_names, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(preds, labels_arr):
        cm[l, p] += 1
    print("\nPer-class metrics:")
    f1s = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        f1s.append(f1)
        print(f"  {name:>10}  acc={tp/max(cm[i,:].sum(),1)*100:.2f}%  "
              f"prec={prec*100:.2f}%  recall={rec*100:.2f}%  F1={f1*100:.2f}%  n={cm[i,:].sum()}")
    print(f"\nMacro F1   : {np.mean(f1s)*100:.2f}%")
    print(f"Weighted F1: {sum(f1s[i]*cm[i,:].sum() for i in range(num_classes))/len(labels_arr)*100:.2f}%")
    print(f"Overall acc: {(preds==labels_arr).mean()*100:.2f}%")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print("         " + "  ".join(f"{n:>10}" for n in class_names))
    for i, name in enumerate(class_names):
        print(f"{name:>8} " + "  ".join(f"{cm[i,j]:>10d}" for j in range(num_classes)))


def traj_to_image(traj_norm, img_size=64):
    # lon → x axis, lat → y axis (flipped so north is up)
    img = np.zeros((img_size, img_size), dtype=np.float32)
    lat = traj_norm[:, 0]
    lon = traj_norm[:, 1]
    px = np.clip((lon * (img_size - 1)).astype(int), 0, img_size - 1)
    py = np.clip(((1.0 - lat) * (img_size - 1)).astype(int), 0, img_size - 1)
    for i in range(len(px) - 1):
        x0, y0 = px[i], py[i]
        x1, y1 = px[i+1], py[i+1]
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(steps + 1):
            t = s / steps
            xi = np.clip(int(round(x0 + t * (x1 - x0))), 0, img_size - 1)
            yi = np.clip(int(round(y0 + t * (y1 - y0))), 0, img_size - 1)
            img[yi, xi] = 1.0
    return img


class TrajectoryImageDataset(Dataset):
    def __init__(self, X, y, img_size=64):
        self.y = torch.tensor(y, dtype=torch.long)
        print(f"  rendering {len(X)} images...", end=" ", flush=True)
        imgs = np.stack([traj_to_image(x, img_size) for x in X])
        print("done")
        self.imgs = torch.tensor(imgs[:, None, :, :], dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.imgs[idx], self.y[idx]


class TrajCNN(nn.Module):
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_epoch(model, loader, optimiser, device, class_weights):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = F.cross_entropy(logits, labels, weight=class_weights)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item()
        correct += (logits.argmax(1) == labels).sum().item()
        total   += len(labels)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def eval_epoch(model, loader, device, class_weights):
    model.eval()
    total_loss = correct = total = 0
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = F.cross_entropy(logits, labels, weight=class_weights)
        total_loss += loss.item()
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total   += len(labels)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return total_loss / len(loader), correct / total, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",       default="trajectories_fixed.pkl")
    parser.add_argument("--img_size",  type=int,   default=64)
    parser.add_argument("--epochs",    type=int,   default=60)
    parser.add_argument("--batch",     type=int,   default=32)
    parser.add_argument("--lr",        type=float, default=1e-3)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--dropout",   type=float, default=0.4)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X           = data["X"]
    y           = data["y"]
    seg_ids     = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))
    class_names = data["labels"]
    num_classes = len(class_names)

    print(f"{len(X)} windows  classes={class_names}")
    counts = np.bincount(y, minlength=num_classes)
    print(f"class dist: { {class_names[i]: int(c) for i,c in enumerate(counts)} }")

    trn_idx, val_idx = segment_split(seg_ids, args.val_split, args.seed)
    print(f"{len(trn_idx)} train  {len(val_idx)} val")

    trn_counts = np.bincount(y[trn_idx], minlength=num_classes)
    cw = torch.tensor([1.0 / max(c, 1) for c in trn_counts], dtype=torch.float32)
    cw = (cw / cw.sum() * num_classes).to(device)

    trn_ds = TrajectoryImageDataset(X[trn_idx], y[trn_idx], args.img_size)
    val_ds = TrajectoryImageDataset(X[val_idx], y[val_idx], args.img_size)

    sample_w   = torch.tensor([1.0 / max(trn_counts[yi], 1) for yi in y[trn_idx]])
    sampler    = WeightedRandomSampler(sample_w, num_samples=len(trn_idx), replacement=True)
    trn_loader = DataLoader(trn_ds, batch_size=args.batch, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model     = TrajCNN(num_classes=num_classes, dropout=args.dropout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-5)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n{'ep':>4} {'trn_loss':>9} {'trn_acc':>8} {'val_loss':>9} {'val_acc':>8}")
    print("-" * 44)

    best_val_acc = -1.0
    best_state   = None
    best_preds   = None
    best_labels  = None

    for epoch in range(1, args.epochs + 1):
        trn_loss, trn_acc           = train_epoch(model, trn_loader, optimiser, device, cw)
        val_loss, val_acc, vp, vl   = eval_epoch(model, val_loader, device, cw)
        scheduler.step()
        marker = " ←" if val_acc > best_val_acc else ""
        print(f"{epoch:>4d} {trn_loss:>9.4f} {trn_acc*100:>7.2f}% "
              f"{val_loss:>9.4f} {val_acc*100:>7.2f}%{marker}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds   = vp.copy()
            best_labels  = vl.copy()

    print(f"\nbest val acc: {best_val_acc*100:.2f}%")
    print_metrics(best_preds, best_labels, class_names, num_classes)


if __name__ == "__main__":
    main()