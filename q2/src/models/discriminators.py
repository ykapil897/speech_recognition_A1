# src/models/discriminators.py
import torch.nn as nn

class SpeakerDiscriminator(nn.Module):
    def __init__(self, emb_dim, n_speakers):
        super().__init__()
        self.fc = nn.Linear(emb_dim, n_speakers)

    def forward(self, x):
        return self.fc(x)


class EnvironmentDiscriminator(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        return self.net(x)