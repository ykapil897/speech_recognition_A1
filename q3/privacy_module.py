import torch
import torch.nn as nn
import torch.nn.functional as F

STYLE_MAP = {
    "male_young": 0,
    "male_old": 1,
    "female_young": 2,
    "female_old": 3,
    "unknown": 4
}

def get_style_id(gender, age):
    if gender == "male" and age in ["teens", "twenties"]:
        return 0
    elif gender == "male":
        return 1
    elif gender == "female" and age in ["teens", "twenties"]:
        return 2
    elif gender == "female":
        return 3
    else:
        return 4

# ---------- Encoder ----------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(80, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)   # (B, 128, T)


# ---------- Style Embedding ----------
class StyleEmbedding(nn.Module):
    def __init__(self, num_styles=5, embed_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(num_styles, embed_dim)

    def forward(self, style_id, T):
        # (B, embed_dim) → (B, embed_dim, T)
        style = self.embedding(style_id)
        style = style.unsqueeze(-1).expand(-1, -1, T)
        return style


# ---------- Decoder ----------
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(128 + 64, 256, kernel_size=5, padding=2),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.ReLU(),

            nn.Conv1d(256, 80, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.net(x)   # (B, 80, T)


# ---------- Full Model ----------
class PrivacyVoiceModel(nn.Module):
    def __init__(self, num_styles=5):
        super().__init__()

        self.encoder = Encoder()
        self.style_embed = StyleEmbedding(num_styles=num_styles)
        self.decoder = Decoder()

    def forward(self, mel, style_id):
        """
        mel: (B, 80, T)
        style_id: (B,)
        """

        content = self.encoder(mel)  # (B, 128, T)

        style = self.style_embed(style_id, content.shape[-1])

        combined = torch.cat([content, style], dim=1)

        out = self.decoder(combined)

        return out