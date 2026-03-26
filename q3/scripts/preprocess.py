import os
import torch
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

# Base directory = project root (relative, not hardcoded absolute)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MEL_DIR = os.path.join(DATA_DIR, "mels")

df = pd.read_csv(os.path.join(DATA_DIR, "metadata.tsv"), sep="\t")

# ---- Mel filter bank ----
def mel_filterbank(sr=16000, n_fft=400, n_mels=80):
    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    def mel_to_hz(mel):
        return 700 * (10**(mel / 2595) - 1)

    f_min, f_max = 0, sr // 2
    mels = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz = mel_to_hz(mels)

    bins = np.floor((n_fft + 1) * hz / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1))

    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]

        for j in range(left, center):
            fb[i - 1, j] = (j - left) / (center - left + 1e-8)

        for j in range(center, right):
            fb[i - 1, j] = (right - j) / (right - center + 1e-8)

    return torch.tensor(fb, dtype=torch.float32)


mel_fb = mel_filterbank()


# ---- MP3 → waveform ----
def load_audio(path):
    data, sr = sf.read(path)

    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = torch.tensor(data, dtype=torch.float32)
    return data, sr


# ---- Convert to Mel ----
def wav_to_mel(path):
    waveform, sr = load_audio(path)

    # STFT
    spec = torch.stft(
        waveform,
        n_fft=400,
        hop_length=160,
        win_length=400,
        return_complex=True
    )

    spec = torch.abs(spec) ** 2

    mel = torch.matmul(mel_fb, spec)
    mel = torch.log(mel + 1e-9)

    return mel.numpy()


# ---- Process dataset ----
mel_paths = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    try:
        mel = wav_to_mel(row["path"])

        mel_file = os.path.join(MEL_DIR, f"mel_{i}.npy")
        np.save(mel_file, mel)

        mel_paths.append(mel_file)

    except Exception as e:
        print(f"Error: {row['path']}")
        mel_paths.append(None)

df["mel_path"] = mel_paths
df.to_csv(os.path.join(DATA_DIR, "metadata.tsv"), sep="\t", index=False)

print("Mel spectrograms generated")