# src/models/disentangler_gated.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedDisentangler(nn.Module):
    def __init__(self, input_dim=256, latent_dim=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim),
            nn.BatchNorm1d(input_dim)
        )

        # 🔥 learnable gate
        self.gate = nn.Linear(latent_dim, latent_dim)

    def forward(self, emb):
        z = self.encoder(emb)

        gate = torch.sigmoid(self.gate(z))

        spk = z * gate
        env = z * (1 - gate)

        # normalize
        spk = F.normalize(spk, dim=1)
        env = F.normalize(env, dim=1)

        recon = self.decoder(z)

        return spk, env, recon