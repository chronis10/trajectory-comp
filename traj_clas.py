import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from traj_gen import TrajectoryDataset
from traj_vq import TrajectoryVQVAE
from models import TinyCNNClassifier
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

class AISDatasetWrapper:
    def __init__(self, ais_dataset):
        self.ais_dataset = ais_dataset
        self.pattern_to_label = {"normal": 0}
    
    def __len__(self):
        return len(self.ais_dataset)
    
    def __getitem__(self, idx):
        traj = self.ais_dataset[idx]
        return ([traj], "", torch.tensor(0, dtype=torch.long))

def train_classifier(dataset_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset and split
    if dataset_path:
        from ais_dataset import AISDataset
        ais_dataset = AISDataset(dataset_path, window_size=64)
        full_dataset = AISDatasetWrapper(ais_dataset)
    else:
        full_dataset = TrajectoryDataset(
            num_trajectories=50_000,
            trajectory_length=512,
            window_sizes=[64],
            abnormal_prob=0.3
        )
    
    # Extract label names and number of classes
    label_names = list(full_dataset.pattern_to_label.keys())
    num_classes = len(label_names)
    
    train_size = int(0.8 * len(full_dataset))
    train_dataset, test_dataset = random_split(full_dataset, [train_size, len(full_dataset) - train_size])
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Load pretrained VQVAE
    vqvae = TrajectoryVQVAE(embedding_dim=128, num_embeddings=1024).to(device)
    vqvae.load_state_dict(torch.load("trajectory_seq_vqvae.pth"))
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad = False

    # Classifier
    classifier = TinyCNNClassifier(input_dim=128, num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=2e-4)
    criterion = nn.CrossEntropyLoss()

    # Training loop 
    for epoch in range(100):
        classifier.train()
        for windows, descriptions, labels in train_loader:
            x = windows[-1].to(device)
            labels = labels.to(device)

            with torch.no_grad():
                z = vqvae.encoder(x)
                z = F.normalize(z, dim=-1)
                z_q, _ = vqvae.quantizer(z)

            logits = classifier(z_q)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    # Evaluation
    classifier.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for windows, _, labels in test_loader:
            x = windows[-1].to(device)
            labels = labels.to(device)

            z = vqvae.encoder(x)
            z = F.normalize(z, dim=-1)
            z_q, _ = vqvae.quantizer(z)

            logits = classifier(z_q)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Metrics and Confusion Matrix
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"\nF1 Score on test set: {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=label_names)
    
    os.makedirs("output", exist_ok=True)
    disp.plot(cmap="Blues", values_format=".1%")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix.png")
    plt.close()
    
    torch.save(classifier.state_dict(), "output/tiny_cnn_classifier.pth")
    print("Model and confusion matrix saved to 'output/' directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None, help="Path to AIS dataset CSV (optional)")
    args = parser.parse_args()
    
    train_classifier(args.dataset)