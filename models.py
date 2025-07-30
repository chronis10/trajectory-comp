from torch import nn

class TinyCNNClassifier(nn.Module):
    def __init__(self, input_dim=64, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # output shape: (B, 64, 1)
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (B, T, D) → (B, D, T)
        x = x.permute(0, 2, 1)
        return self.net(x)
