# eval.py
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.models.baseline_cnn import BaselineCNN
from src.models.disentangler import Disentangler
from src.models.disentangler_gated import GatedDisentangler
from src.data.dataset import VoxCelebDataset
from src.utils.audio_utils import load_mel
from src.utils.metrics import compute_eer

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = VoxCelebDataset("src/data/librispeech_subset")

# 🔹 simple loader (no triplets)
def simple_collate(batch):
    xs = []
    ys = []

    for s in batch:
        xs.append(load_mel(s["path"]))
        ys.append(s["spk"])

    return torch.stack(xs), torch.tensor(ys)

loader = DataLoader(dataset, batch_size=32, collate_fn=simple_collate)

# ---------------------------
# LOAD MODELS
# ---------------------------

model = BaselineCNN(n_speakers=len(dataset.spk_to_idx)).to(device)
# disentangler = Disentangler(256, 256).to(device)
disentangler = GatedDisentangler(256, 256).to(device)

ckpt = torch.load("results/checkpoints/gated_disentangler.pth")

model.load_state_dict(ckpt["model"])
disentangler.load_state_dict(ckpt["disentangler"])

model.eval()
disentangler.eval()

# ---------------------------
# EXTRACT EMBEDDINGS
# ---------------------------

embeddings_baseline = []
embeddings_disent = []
labels = []

with torch.no_grad():
    for x, y in loader:
        x = x.to(device)

        emb, _ = model(x)
        spk, _, _ = disentangler(emb)

        embeddings_baseline.append(emb.cpu())
        embeddings_disent.append(spk.cpu())
        labels.extend(y.numpy())

embeddings_baseline = torch.cat(embeddings_baseline).numpy()
embeddings_disent = torch.cat(embeddings_disent).numpy()
labels = np.array(labels)

# ---------------------------
# COMPUTE EER
# ---------------------------

def compute_scores(embeddings, labels):
    scores = []
    gt = []

    for i in range(len(embeddings)):
        for j in range(i+1, len(embeddings)):
            sim = np.dot(embeddings[i], embeddings[j])
            scores.append(sim)
            gt.append(int(labels[i] == labels[j]))

    return compute_eer(gt, scores)

eer_base = compute_scores(embeddings_baseline, labels)
eer_disent = compute_scores(embeddings_disent, labels)

print("Baseline EER:", eer_base)
print("Disentangled EER:", eer_disent)


df = pd.DataFrame({
    "model": ["baseline", "disentangled"],
    "EER": [eer_base, eer_disent]
})

df.to_csv("results/tables/results_gated.csv", index=False)

plt.bar(["Baseline", "Disentangled"], [eer_base, eer_disent])
plt.ylabel("EER")
plt.title("Model Comparison")
plt.savefig("results/plots/eer_gated.png")

tsne = TSNE(n_components=2)

emb_2d = tsne.fit_transform(embeddings_disent[:500])

plt.scatter(emb_2d[:,0], emb_2d[:,1], c=labels[:500], cmap="tab10")
plt.title("t-SNE (Disentangled Embeddings)")
plt.savefig("results/plots/tsne_gated.png")