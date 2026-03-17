import argparse
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from _model_def import VQVAE


def segment_split(seg_ids, val_split=0.2, seed=42):
    unique_segs = np.unique(seg_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_segs)
    n_val = max(1, int(len(unique_segs) * val_split))
    val_segs = set(unique_segs[:n_val])
    val_mask = np.array([s in val_segs for s in seg_ids])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", required=True)
    parser.add_argument("--pkl", default="trajectories_fixed.pkl")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.pth, map_location=device)
    class_names = ckpt["class_names"]
    num_classes  = len(class_names)
    print(f"Classes: {class_names}")

    with open(args.pkl, "rb") as f:
        data = pickle.load(f)

    X       = torch.tensor(data["X"], dtype=torch.float32)
    y       = torch.tensor(data["y"], dtype=torch.long)
    seg_ids = np.array(data.get("seg_ids", np.arange(len(X)).astype(str)))

    _, val_idx = segment_split(seg_ids, args.val_split, args.seed)
    val_ds     = TensorDataset(X[val_idx], y[val_idx])
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    print(f"Val windows: {len(val_idx)}")

    saved_args = ckpt.get("args", {})
    model = VQVAE(
        in_channels=5,
        embedding_dim=saved_args.get("embedding_dim", 128),
        num_embeddings=saved_args.get("num_embeddings", 512),
        hidden_channels=saved_args.get("hidden_channels", 256),
        num_classes=num_classes,
        dead_threshold=saved_args.get("dead_threshold", 0.5),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            _, _, _, _, logits, _ = model(X_batch)
            preds = logits.argmax(1).cpu()
            all_preds.append(preds)
            all_labels.append(y_batch)

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for p, l in zip(all_preds, all_labels):
        cm[l, p] += 1

    print(f"\nConfusion matrix (rows=true, cols=pred):")
    header = "          " + "  ".join(f"{n:>10}" for n in class_names)
    print(header)
    for i, name in enumerate(class_names):
        row = f"{name:>9} " + "  ".join(f"{cm[i,j]:>10d}" for j in range(num_classes))
        print(row)

    print(f"\nPer-class metrics:")
    f1_scores = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-8)
        f1_scores.append(f1)
        acc = tp / max(cm[i, :].sum(), 1)
        print(f"  {name:>10}  acc={acc*100:.2f}%  precision={precision*100:.2f}%  "
              f"recall={recall*100:.2f}%  F1={f1*100:.2f}%  n={cm[i,:].sum()}")

    overall_acc = (all_preds == all_labels).mean()
    macro_f1    = np.mean(f1_scores)
    weighted_f1 = sum(f1_scores[i] * cm[i,:].sum() for i in range(num_classes)) / len(all_labels)

    print(f"\nOverall accuracy : {overall_acc*100:.2f}%")
    print(f"Macro F1         : {macro_f1*100:.2f}%")
    print(f"Weighted F1      : {weighted_f1*100:.2f}%")


if __name__ == "__main__":
    main()