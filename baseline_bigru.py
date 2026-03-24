import argparse
import pickle
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def segment_split(seg_ids, val_split, seed):
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val = max(1, int(len(unique_segs) * val_split))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    print(f"Segment split: {len(unique_segs)} segments → {len(unique_segs)-n_val} train, {n_val} val")
    print(f"  Windows: {(~val_mask).sum()} train, {val_mask.sum()} val")
    return np.where(~val_mask)[0], np.where(val_mask)[0]


def zero_mean_coords(X):
    X = X.clone()
    X[:, :, :2] = X[:, :, :2] - X[:, 0:1, :2]
    return X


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


class BiGRUClassifier(nn.Module):
    def __init__(self, in_channels=5, hidden_dim=128, num_layers=2,
                 num_classes=2, dropout=0.3):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        x = self.in_proj(x)
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))


def run_epoch(model, loader, optimiser, device, is_train):
    model.train(is_train)
    total_loss = 0.0
    all_preds, all_labels = [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = F.cross_entropy(logits, y_batch)
            if is_train:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            total_loss += loss.item()
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(y_batch.cpu())
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return total_loss / len(loader), (all_preds == all_labels).mean(), all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",        default="trajectories_fixed.pkl")
    parser.add_argument("--epochs",     type=int,   default=60)
    parser.add_argument("--batch",      type=int,   default=64)
    parser.add_argument("--hidden_dim", type=int,   default=128)
    parser.add_argument("--num_layers", type=int,   default=2)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--val_split",  type=float, default=0.2)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--out",        default=None)
    args = parser.parse_args()

    if args.out is None:
        ts = datetime.now().strftime("%m%d_%H%M")
        args.out = f"bigru_h{args.hidden_dim}_ep{args.epochs}_{ts}.pth"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Output → {args.out}\nDevice : {device}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X = zero_mean_coords(torch.tensor(data["X"], dtype=torch.float32))
    y = torch.tensor(data["y"], dtype=torch.long)
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))
    labels = data["labels"]
    num_classes = len(labels)

    print(f"Dataset: {len(X)} windows  classes={labels}")
    counts = np.bincount(y.numpy(), minlength=num_classes)
    print(f"Class dist: { {labels[i]: int(c) for i,c in enumerate(counts)} }")

    trn_idx, val_idx = segment_split(seg_ids, args.val_split, args.seed)

    trn_labels = y[trn_idx].numpy()
    trn_counts = np.bincount(trn_labels, minlength=num_classes)
    sw = torch.tensor([1.0 / max(trn_counts[yi], 1) for yi in trn_labels])
    sampler = WeightedRandomSampler(sw, num_samples=len(trn_idx), replacement=True)

    trn_loader = DataLoader(TensorDataset(X[trn_idx], y[trn_idx]),
                            batch_size=args.batch, sampler=sampler)
    val_loader = DataLoader(TensorDataset(X[val_idx], y[val_idx]),
                            batch_size=args.batch, shuffle=False)

    model = BiGRUClassifier(
        in_channels=X.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)
    print(f"BiGRU params: {sum(p.numel() for p in model.parameters()):,}")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-5)

    best_val_acc  = -1.0
    best_state    = None
    best_preds    = None
    best_labels   = None

    print(f"\n{'Ep':>4}  {'TrnLoss':>8}  {'TrnAcc':>7}  {'ValLoss':>8}  {'ValAcc':>7}")
    print("-" * 48)

    for epoch in range(1, args.epochs + 1):
        trn_loss, trn_acc, _, _   = run_epoch(model, trn_loader, optimiser, device, is_train=True)
        val_loss, val_acc, vp, vl = run_epoch(model, val_loader, None, device, is_train=False)
        scheduler.step()
        marker = " ←" if val_acc > best_val_acc else ""
        print(f"{epoch:>4d}  {trn_loss:>8.5f}  {trn_acc*100:>6.2f}%  "
              f"{val_loss:>8.5f}  {val_acc*100:>6.2f}%{marker}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds   = vp.copy()
            best_labels  = vl.copy()

    print(f"\nBest val acc: {best_val_acc*100:.2f}%")
    print_metrics(best_preds, best_labels, labels, num_classes)

    torch.save(dict(model_state=best_state, args=vars(args),
                    class_names=labels, num_classes=num_classes,
                    best_val_acc=best_val_acc), args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()