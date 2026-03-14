"""
Script 3: Evaluate VQ-VAE classifier & latent-space quality
============================================================
1. Loads PKL dataset and PTH model checkpoint
2. Runs full dataset through the VQ-VAE encoder
3. Evaluates the joint (reconstruction + classification) model
4. Trains stand-alone SVM/kNN on frozen latent vectors
5. Prints confusion matrix, per-class F1, ROC AUC
6. Saves summary figure: loss curves + confusion matrix + PCA

Usage
-----
python classify_vqvae.py --pkl trajectories.pkl --pth vqvae.pth
"""

import argparse
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from _model_def import VQVAE


def load_model(pth_path: str, device):
    ckpt  = torch.load(pth_path, map_location=device, weights_only=False)
    a     = ckpt["args"]
    model = VQVAE(
        in_channels=5,
        embedding_dim=a["embedding_dim"],
        num_embeddings=a["num_embeddings"],
        num_classes=ckpt["num_classes"],
        seq_len=a.get("seq_len", 512),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def get_latents(model, X_tensor, device, batch=32):
    """
    X_tensor : (N, T, 5)  — normalised, NOT permuted
    returns  : latents (N, D), logits (N, num_classes)
    """
    latents, logits_all = [], []
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch, shuffle=False)
    for (xb,) in loader:
        xb     = xb.to(device)                 # (B, T, 5)
        z_q    = model.encode(xb)              # (B, T, D)
        h      = z_q.mean(dim=1)               # (B, D) global avg pool
        logits = model.classifier(z_q)
        latents.append(h.cpu().numpy())
        logits_all.append(logits.cpu().numpy())
    return np.concatenate(latents, 0), np.concatenate(logits_all, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="trajectories.pkl")
    parser.add_argument("--pth", default="vqvae.pth")
    parser.add_argument("--out", default="classification_report.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── data  — (N, T, 5), NOT permuted
    with open(args.pkl, "rb") as f:
        data = pickle.load(f)
    X           = torch.tensor(data["X"], dtype=torch.float32)  # (N, T, 5)
    y           = data["y"]
    class_names = data["labels"]
    print(f"Dataset: {X.shape[0]} windows, shape={tuple(X.shape)}, classes={class_names}")

    # ── model
    model, ckpt = load_model(args.pth, device)
    history     = ckpt.get("history", [])

    # ── latent extraction
    print("Extracting latent representations …")
    Z, logits        = get_latents(model, X, device)
    y_pred_end2end   = logits.argmax(1)

    # ── end-to-end classification
    print("\n=== VQ-VAE Joint Classifier ===")
    print(classification_report(y, y_pred_end2end, target_names=class_names))
    acc_e2e = (y_pred_end2end == y).mean()
    print(f"Accuracy: {acc_e2e*100:.2f}%")

    if len(class_names) == 2:
        probs = torch.tensor(logits).softmax(1)[:, 1].numpy()
        auc   = roc_auc_score(y, probs)
        print(f"ROC AUC : {auc:.4f}")

    # ── SVM on frozen latents
    print("\n=== SVM on VQ-VAE latent vectors (5-fold CV) ===")
    svm_pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=10))])
    cv_svm   = cross_val_score(svm_pipe, Z, y, cv=StratifiedKFold(5), scoring="accuracy")
    print(f"SVM  CV acc: {cv_svm.mean()*100:.2f}% ± {cv_svm.std()*100:.2f}%")

    print("\n=== kNN on VQ-VAE latent vectors (5-fold CV) ===")
    knn_pipe = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(5))])
    cv_knn   = cross_val_score(knn_pipe, Z, y, cv=StratifiedKFold(5), scoring="accuracy")
    print(f"kNN  CV acc: {cv_knn.mean()*100:.2f}% ± {cv_knn.std()*100:.2f}%")

    # ── Figure
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("VQ-VAE Trajectory Compression — Classification Results",
                 fontsize=14, fontweight="bold")

    if history:
        epochs    = [h["epoch"]     for h in history]
        trn_loss  = [h["trn_loss"]  for h in history]
        val_loss  = [h["val_loss"]  for h in history]
        trn_acc   = [h["trn_acc"]   for h in history]
        val_acc   = [h["val_acc"]   for h in history]
        trn_recon = [h["trn_recon"] for h in history]
        val_recon = [h["val_recon"] for h in history]

        ax1 = fig.add_subplot(2, 3, 1)
        ax1.plot(epochs, trn_loss,  label="train total")
        ax1.plot(epochs, val_loss,  label="val total")
        ax1.set_title("Total Loss"); ax1.legend(); ax1.set_xlabel("Epoch")

        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(epochs, trn_recon, label="train recon")
        ax2.plot(epochs, val_recon, label="val recon")
        ax2.set_title("Reconstruction Loss"); ax2.legend(); ax2.set_xlabel("Epoch")

        ax3 = fig.add_subplot(2, 3, 3)
        ax3.plot(epochs, [a*100 for a in trn_acc], label="train")
        ax3.plot(epochs, [a*100 for a in val_acc],  label="val")
        ax3.set_title("Classification Accuracy (%)"); ax3.legend(); ax3.set_xlabel("Epoch")

    ax4 = fig.add_subplot(2, 3, 4)
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred_end2end, display_labels=class_names,
        ax=ax4, colorbar=False, cmap="Blues"
    )
    ax4.set_title("Confusion Matrix — Joint VQ-VAE Classifier")

    ax5 = fig.add_subplot(2, 3, 5)
    Z2 = PCA(n_components=2).fit_transform(Z)
    for ci, cname in enumerate(class_names):
        mask = (y == ci)
        ax5.scatter(Z2[mask, 0], Z2[mask, 1], label=cname, alpha=0.6, s=30)
    ax5.set_title("Latent Space PCA (2D)")
    ax5.legend()

    ax6 = fig.add_subplot(2, 3, 6)
    methods = ["VQ-VAE\nJoint", "SVM on\nlatents", "kNN on\nlatents"]
    accs    = [acc_e2e * 100, cv_svm.mean() * 100, cv_knn.mean() * 100]
    errs    = [0,             cv_svm.std()  * 100, cv_knn.std()  * 100]
    bars    = ax6.bar(methods, accs, yerr=errs, capsize=6,
                      color=["steelblue", "darkorange", "forestgreen"])
    ax6.set_ylim(0, 105)
    ax6.set_ylabel("Accuracy (%)")
    ax6.set_title("Method Comparison")
    for bar, acc in zip(bars, accs):
        ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved → {args.out}")


if __name__ == "__main__":
    main()