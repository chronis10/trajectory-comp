"""
Bidirectional 2-layer LSTM classifier for trajectory sequences.
Input: (B, T, input_dim) raw feature sequence.
Output: (B, num_classes) logits.
"""

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim=5, hidden_size=128, num_layers=2,
                 dropout=0.3, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, num_classes)

    def forward(self, x):
        # x: (B, T, input_dim)
        _, (h_n, _) = self.lstm(x)
        # concat final forward and backward hidden states
        h_cat = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # (B, 2*hidden_size)
        return self.classifier(self.dropout(h_cat))     # (B, num_classes)