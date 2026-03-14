"""
Script 5: Baseline classifiers — LSTM & tiny CNN on trajectory images
======================================================================
Baselines from the professor's instructions:
  (a) Tiny-CNN  : convert each trajectory to a 2D "image" then classify
  (b) LSTM      : treat each feature channel as a time-series

Both are trained on the same PKL file (post-sampling, 512 pts, 5 features).
Results are printed and compared with a bar chart.

Image encoding for CNN
  • Each trajectory is a (5, 512) 1-D signal.
  • To make a 2D image we tile the 5 channels as a (5, 512) grey image
    after further downsampling to (64, 64) for tractability.
  • Alternatively (--mode latlon_image) we render the lat/lon path onto a
    black canvas, producing a real top-down map image.

Usage
-----
python 5_baselines.py --pkl trajectories.pkl --out baselines.png \
       --epochs 50 --batch 16
"""

import argparse
import pickle
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset, random_split

warnings.filterwarnings("ignore")


def set_seed(s=42):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ── Trajectory → 2-D image ────────────────────────────────────────────────────

def traj_to_image(x_5_T, img_size=64):
    """
    x_5_T: (5, T) normalised features
    Returns: (1, img_size, img_size) tensor

    Strategy: use the lat/lon pair to draw on a canvas (top-down path image).
    """
    lat = x_5_T[0].numpy()
    lon = x_5_T[1].numpy()

    # min-max to [1, img_size-2]
    def scale(a, lo, hi, sz):
        if hi == lo:
            return np.full_like(a, sz // 2, dtype=int)
        return ((a - lo) / (hi - lo) * (sz - 3) + 1).astype(int)

    img = np.zeros((img_size, img_size), dtype=np.float32)
    r = scale(lat, lat.min(), lat.max(), img_size)
    c = scale(lon, lon.min(), lon.max(), img_size)
    for i in range(len(r)):
        img[r[i], c[i]] = 1.0
        # draw thick dot for visibility
        if r[i] > 0:           img[r[i]-1, c[i]] = 0.6
        if r[i] < img_size-1:  img[r[i]+1, c[i]] = 0.6
        if c[i] > 0:           img[r[i], c[i]-1] = 0.6
        if c[i] < img_size-1:  img[r[i], c[i]+1] = 0.6

    return torch.tensor(img).unsqueeze(0)  # (1, H, W)


def build_image_dataset(X, y, img_size=64):
    imgs = [traj_to_image(X[i], img_size) for i in range(len(X))]
    imgs = torch.stack(imgs)   # (N, 1, H, W)
    return TensorDataset(imgs, torch.tensor(y, dtype=torch.long))


# ── Tiny CNN ──────────────────────────────────────────────────────────────────

class TinyCNN(nn.Module):
    def __init__(self, num_classes: int, img_size: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,  16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        final = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * final * final, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── LSTM ──────────────────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int = 5, hidden: int = 128,
                 n_layers: int = 2, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0,
                            bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (B, T, 5)
        out, (h, _) = self.lstm(x)
        # concat last forward & backward hidden state
        h_cat = torch.cat([h[-2], h[-1]], dim=1)  # (B, 2*hidden)
        return self.head(h_cat)


# ── Generic training loop ─────────────────────────────────────────────────────

def train_model(model, trn_loader, val_loader, device, epochs, lr=1e-3):
    opt  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    history = {"trn_acc": [], "val_acc": [], "trn_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        c, t, lsum = 0, 0, 0.0
        for xb, yb in trn_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss   = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            c    += (logits.argmax(1) == yb).sum().item()
            t    += len(yb); lsum += loss.item()
        sched.step()
        trn_acc  = c / t
        trn_loss = lsum / len(trn_loader)

        model.eval()
        c, t, lsum = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss   = F.cross_entropy(logits, yb)
                c    += (logits.argmax(1) == yb).sum().item()
                t    += len(yb); lsum += loss.item()
        val_acc  = c / t
        val_loss = lsum / len(val_loader)

        history["trn_acc"].append(trn_acc)
        history["val_acc"].append(val_acc)
        history["trn_loss"].append(trn_loss)
        history["val_loss"].append(val_loss)

        if epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  trn_acc={trn_acc*100:.1f}%  "
                  f"val_acc={val_acc*100:.1f}%  val_loss={val_loss:.4f}")

    return history


@torch.no_grad()
def predict_all(model, loader, device):
    preds, trues = [], []
    model.eval()
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.extend(logits.argmax(1).cpu().numpy())
        trues.extend(yb.numpy())
    return np.array(trues), np.array(preds)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",        default="trajectories.pkl")
    parser.add_argument("--out",        default="baselines.png")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch",      type=int,   default=16)
    parser.add_argument("--img_size",   type=int,   default=64)
    parser.add_argument("--lstm_hidden",type=int,   default=128)
    parser.add_argument("--val_split",  type=float, default=0.2)
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X_seq = torch.tensor(data["X"], dtype=torch.float32)    # (N, T, 5)
    y     = data["y"]
    class_names = data["labels"]
    num_classes = len(class_names)
    N           = len(X_seq)

    val_len = max(1, int(N * args.val_split))
    trn_len = N - val_len
    g       = torch.Generator().manual_seed(args.seed)

    histories = {}
    final_accs = {}

    # ══════════════════════════════════════════════════════════════
    # (A) Tiny CNN — trajectory image
    # ══════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("(A) Tiny CNN on trajectory images")
    print("="*60)

    img_ds = build_image_dataset(X_seq.permute(0, 2, 1), y, args.img_size)
    trn_img, val_img = random_split(img_ds, [trn_len, val_len], generator=g)
    trn_img_loader = DataLoader(trn_img, batch_size=args.batch, shuffle=True)
    val_img_loader = DataLoader(val_img, batch_size=args.batch, shuffle=False)

    cnn_model = TinyCNN(num_classes, args.img_size).to(device)
    n_cnn     = sum(p.numel() for p in cnn_model.parameters())
    print(f"Tiny-CNN parameters: {n_cnn:,}")

    hist_cnn = train_model(cnn_model, trn_img_loader, val_img_loader,
                           device, args.epochs)
    y_true_cnn, y_pred_cnn = predict_all(cnn_model, val_img_loader, device)
    acc_cnn = (y_true_cnn == y_pred_cnn).mean()
    print(f"\nCNN val accuracy: {acc_cnn*100:.2f}%")
    print(classification_report(y_true_cnn, y_pred_cnn, target_names=class_names))
    histories["CNN"]  = hist_cnn
    final_accs["CNN"] = acc_cnn

    # ══════════════════════════════════════════════════════════════
    # (B) Bidirectional LSTM
    # ══════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("(B) Bidirectional LSTM on feature time-series")
    print("="*60)

    seq_ds = TensorDataset(X_seq, torch.tensor(y, dtype=torch.long))
    trn_seq, val_seq = random_split(seq_ds, [trn_len, val_len], generator=g)
    trn_seq_loader = DataLoader(trn_seq, batch_size=args.batch, shuffle=True)
    val_seq_loader = DataLoader(val_seq, batch_size=args.batch, shuffle=False)

    lstm_model = LSTMClassifier(
        input_dim=5, hidden=args.lstm_hidden,
        n_layers=2, num_classes=num_classes).to(device)
    n_lstm = sum(p.numel() for p in lstm_model.parameters())
    print(f"LSTM parameters: {n_lstm:,}")

    hist_lstm = train_model(lstm_model, trn_seq_loader, val_seq_loader,
                            device, args.epochs)
    y_true_lstm, y_pred_lstm = predict_all(lstm_model, val_seq_loader, device)
    acc_lstm = (y_true_lstm == y_pred_lstm).mean()
    print(f"\nLSTM val accuracy: {acc_lstm*100:.2f}%")
    print(classification_report(y_true_lstm, y_pred_lstm, target_names=class_names))
    histories["LSTM"] = hist_lstm
    final_accs["LSTM"] = acc_lstm

    # ══════════════════════════════════════════════════════════════
    # Plot
    # ══════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Baseline Models — Trajectory Classification", fontsize=13)

    epochs_arr = np.arange(1, args.epochs + 1)

    # CNN training curves
    ax = axes[0, 0]
    ax.plot(epochs_arr, histories["CNN"]["trn_acc"], label="train")
    ax.plot(epochs_arr, histories["CNN"]["val_acc"],  label="val")
    ax.set_title("Tiny-CNN Accuracy"); ax.set_ylabel("Accuracy"); ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs_arr, histories["CNN"]["trn_loss"], label="train")
    ax.plot(epochs_arr, histories["CNN"]["val_loss"],  label="val")
    ax.set_title("Tiny-CNN Loss"); ax.set_ylabel("Loss"); ax.legend()

    # LSTM training curves
    ax = axes[1, 0]
    ax.plot(epochs_arr, histories["LSTM"]["trn_acc"], label="train", color="darkorange")
    ax.plot(epochs_arr, histories["LSTM"]["val_acc"],  label="val",  color="tomato")
    ax.set_title("LSTM Accuracy"); ax.set_ylabel("Accuracy"); ax.legend()

    ax = axes[1, 1]
    ax.plot(epochs_arr, histories["LSTM"]["trn_loss"], label="train", color="darkorange")
    ax.plot(epochs_arr, histories["LSTM"]["val_loss"],  label="val",  color="tomato")
    ax.set_title("LSTM Loss"); ax.set_ylabel("Loss"); ax.legend()

    # Example trajectory images
    ax = axes[0, 2]
    imgs_sample = build_image_dataset(X_seq[:1].permute(0, 2, 1), y[:1], args.img_size)
    ax.imshow(imgs_sample[0][0].squeeze(), cmap="hot", origin="lower")
    ax.set_title(f"Example Trajectory Image\n(class: {class_names[y[0]]})")
    ax.axis("off")

    # Final comparison bar chart
    ax = axes[1, 2]
    names  = list(final_accs.keys())
    accs   = [v * 100 for v in final_accs.values()]
    colors = ["steelblue", "darkorange"]
    bars   = ax.bar(names, accs, color=colors)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Val Accuracy (%)")
    ax.set_title("Baseline Comparison")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, f"{acc:.1f}%",
                ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nBaseline figure saved → {args.out}")
    print("\nSummary")
    print("-------")
    for name, acc in final_accs.items():
        print(f"  {name:8s}: {acc*100:.2f}%")


if __name__ == "__main__":
    main()