import os
import numpy as np
import torch
import soundfile as sf
from tqdm import tqdm
from scipy.linalg import sqrtm


# ---------- CONFIG ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ORIG_DIR = os.path.join(BASE_DIR, "examples", "original")
TRANS_DIR = os.path.join(BASE_DIR, "examples", "transformed")

# ---------- Audio → Embedding ----------
def load_audio(path):
    audio, sr = sf.read(path)

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    return torch.tensor(audio, dtype=torch.float32)


def compute_mel(waveform):
    window = torch.hann_window(400)

    spec = torch.stft(
        waveform,
        n_fft=400,
        hop_length=160,
        win_length=400,
        window=window,
        return_complex=True
    )

    spec = torch.abs(spec) ** 2

    # simple embedding: mean over time
    embedding = spec.mean(dim=1)  # (freq_bins,)

    return embedding.numpy()


def get_embeddings(folder):
    embs = []

    files = sorted(os.listdir(folder))

    for f in tqdm(files):
        path = os.path.join(folder, f)

        try:
            wav = load_audio(path)
            emb = compute_mel(wav)
            embs.append(emb)
        except:
            continue

    return np.array(embs)


# ---------- Compute Statistics ----------
def compute_stats(embs):
    mu = np.mean(embs, axis=0)
    sigma = np.cov(embs, rowvar=False)
    return mu, sigma


# ---------- FAD Formula ----------
def compute_fad(mu1, sigma1, mu2, sigma2):
    diff = mu1 - mu2

    covmean = sqrtm(sigma1 @ sigma2)

    # handle numerical issue
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fad = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)

    return fad


# ---------- MAIN ----------
print("Extracting embeddings...")

orig_embs = get_embeddings(ORIG_DIR)
trans_embs = get_embeddings(TRANS_DIR)

print("Computing statistics...")

mu1, sigma1 = compute_stats(orig_embs)
mu2, sigma2 = compute_stats(trans_embs)

print("Computing FAD...")

score = compute_fad(mu1, sigma1, mu2, sigma2)

print("\n=== FAD ===")
print(score)


# ---------- SAVE ----------

with open(os.path.join(BASE_DIR, "plots", "fad.txt"), "w") as f:
    f.write(f"FAD: {score}\n")

print("\nSaved → " + os.path.join(BASE_DIR, "plots", "fad.txt"))