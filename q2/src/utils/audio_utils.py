# src/data/audio_utils.py
import torch
import torchaudio
import torch.nn.functional as F
import random

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64
)

MAX_LEN = 300  # time frames (~2–3 sec)


def load_mel(path):
    wav, sr = torchaudio.load(path)

    # mono
    wav = wav.mean(dim=0)

    # 🔥 optional augmentation
    if random.random() < 0.5:
        wav = wav + 0.01 * torch.randn_like(wav)

    mel = mel_transform(wav)
    mel = torch.log(mel + 1e-6)  # (64, T)

    # pad / crop
    if mel.shape[1] > MAX_LEN:
        start = random.randint(0, mel.shape[1] - MAX_LEN)
        mel = mel[:, start:start + MAX_LEN]
    else:
        pad = MAX_LEN - mel.shape[1]
        mel = F.pad(mel, (0, pad))

    return mel.unsqueeze(0)  # (1, 64, T)