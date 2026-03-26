# src/models/baseline_cnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineCNN(nn.Module):
    def __init__(self, n_speakers, emb_dim=256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc_emb = nn.Linear(128, emb_dim)
        self.classifier = nn.Linear(emb_dim, n_speakers)

    def forward(self, x):
        # x: (B, 1, Mel, Time)
        x = self.conv(x)
        x = x.view(x.size(0), -1)

        emb = self.fc_emb(x)
        emb = F.normalize(emb, dim=1)

        logits = self.classifier(emb)
        return emb, logits