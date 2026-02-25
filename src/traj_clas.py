import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traj_gen import FishingTrajectoryDataset, TrajectoryDataset
from traj_vq import TrajectoryVQVAE

_ROOT = Path(__file__).resolve().parent.parent
ASSETS = _ROOT / "assets"
TRAINED = _ROOT / "trained"
CKPT = TRAINED / "trajectory_vqvae.pth"


def evaluate(use_real_data: bool = False, out: str = "confusion_matrix") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_real_data:
        full_dataset = FishingTrajectoryDataset(
            pickle_path=str(_ROOT / "data" / "processed" / "trajectories.pkl"),
            window_sizes=[64],
        )
        num_classes = full_dataset.num_classes
        label_names = ["sailing", "fishing"]

        print("\nReproducing traj_id-based train/test split (seed=42):")
        _, test_idx = full_dataset.split_by_traj_id(test_frac=0.2, seed=42)
        test_dataset = Subset(full_dataset, test_idx)
        print(f"  Evaluating on {len(test_dataset)} test trajectories")

    else:
        full_dataset = TrajectoryDataset(
            num_trajectories=10000,
            trajectory_length=512,
            window_sizes=[64],
            abnormal_prob=0.3,
        )
        num_classes = len(full_dataset.pattern_to_label)
        label_names = list(full_dataset.pattern_to_label.keys())
        n_train = int(0.8 * len(full_dataset))
        test_dataset = Subset(full_dataset, list(range(n_train, len(full_dataset))))

    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=0, shuffle=False)

    if not CKPT.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CKPT}\n"
            "Run: python src/train_traj.py [--real]"
        )

    ckpt = torch.load(CKPT, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        ckpt_classes = ckpt.get("num_classes", num_classes)
        ckpt_emb_dim = ckpt.get("embedding_dim", 64)
        ckpt_num_emb = ckpt.get("num_embeddings", 512)
        ckpt_input_dim = ckpt.get("input_dim", 5)
    else:
        state_dict = ckpt
        ckpt_classes = ckpt["classifier_head.classifier.3.weight"].shape[0]
        ckpt_emb_dim = 64
        ckpt_num_emb = 512
        ckpt_input_dim = 5

    if ckpt_classes != num_classes:
        print(f"Note: checkpoint has {ckpt_classes} classes, dataset has {num_classes}. Using checkpoint value.")
        num_classes = ckpt_classes
        label_names = [str(i) for i in range(num_classes)]

    model = TrajectoryVQVAE(
        input_dim=ckpt_input_dim,
        embedding_dim=ckpt_emb_dim,
        num_embeddings=ckpt_num_emb,
        commitment_cost=0.25,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for windows, _, labels in test_loader:
            _, _, logits = model(windows[-1].to(device))
            y_true.extend(labels.numpy())
            y_pred.extend(logits.argmax(1).cpu().numpy())

    all_labels = list(range(num_classes))
    f1 = f1_score(y_true, y_pred, average="macro", labels=all_labels, zero_division=0)
    print(f"\nF1 Score (macro): {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=all_labels)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    cm_norm = cm.astype(np.float32) / row_sum

    ASSETS.mkdir(parents=True, exist_ok=True)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title("Normalised Confusion Matrix")
    plt.tight_layout()
    img_path = ASSETS / f"{out}_confusion_matrix.png"
    plt.savefig(img_path)
    plt.close()
    print(f"Confusion matrix saved to {img_path}")

    results = {
        "f1_macro": round(float(f1), 6),
        "label_names": label_names,
        "confusion_matrix": {
            "rows": label_names,
            "cols": label_names,
            "values": [
                [round(float(cm_norm[i, j]), 6) for j in range(num_classes)]
                for i in range(num_classes)
            ],
        },
    }
    json_path = ASSETS / f"{out}_avg_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", default="fishing")
    args = parser.parse_args()
    evaluate(use_real_data=args.real, out=args.out)