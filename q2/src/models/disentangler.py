# src/models/disentangler.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Disentangler(nn.Module):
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

        self.split_dim = latent_dim // 2

    def forward(self, emb):
        z = self.encoder(emb)

        # split
        spk = z[:, :self.split_dim]
        env = z[:, self.split_dim:]

        # normalize (important)
        spk = F.normalize(spk, dim=1)
        env = F.normalize(env, dim=1)

        # reconstruct
        z_recon = torch.cat([spk, env], dim=1)
        recon = self.decoder(z_recon)

        return spk, env, recon

    # 🔥 swap speaker codes (for batch pairs)
    def swap(self, spk1, spk2):
        return spk2, spk1