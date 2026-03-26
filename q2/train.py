# train.py
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from src.models.disentangler import Disentangler
from src.models.disentangler_gated import GatedDisentangler
from src.models.discriminators import SpeakerDiscriminator, EnvironmentDiscriminator
from src.models.grl import grad_reverse

from src.losses.reconstruction import reconstruction_loss
from src.losses.env_loss import env_triplet_loss
from src.losses.correlation import correlation_loss

from src.models.baseline_cnn import BaselineCNN
from src.data.dataset import VoxCelebDataset
from src.data.triplet_dataset import TripletDataset
from src.data.collate import collate_triplet

device = "cuda" if torch.cuda.is_available() else "cpu"

base_dataset = VoxCelebDataset("src/data/librispeech_subset")
dataset = TripletDataset(base_dataset)

# loader = DataLoader(dataset, batch_size=32, shuffle=True)
loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_triplet)

model = BaselineCNN(n_speakers=len(base_dataset.spk_to_idx)).to(device)
# disentangler = Disentangler(input_dim=256, latent_dim=256).to(device)
disentangler = GatedDisentangler(256, 256).to(device)
spk_disc = SpeakerDiscriminator(256, len(base_dataset.spk_to_idx)).to(device)
env_disc = EnvironmentDiscriminator(256).to(device)

criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=1e-3)

optimizer = optim.Adam(
    list(model.parameters()) +
    list(disentangler.parameters()) +
    list(spk_disc.parameters()) +
    list(env_disc.parameters()),
    lr=1e-3
)

model.train()
disentangler.train()
spk_disc.train()
env_disc.train()

for epoch in range(10):
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # emb, logits = model(x)
        # loss = criterion(logits, y)


        # get embeddings from baseline model
        emb, _ = model(x)

        # disentangle
        spk, env, recon = disentangler(emb)

        batch_size = spk.shape[0]
        trim_size = (batch_size // 3) * 3

        # trim all consistently
        # spk = spk[:trim_size]
        # env = env[:trim_size]
        # recon = recon[:trim_size]
        # emb = emb[:trim_size]
        # y = y[:trim_size]

        # speaker loss
        logits = spk_disc(spk)
        L_spk = criterion(logits, y)

        # reconstruction
        L_recon = reconstruction_loss(emb, recon)

        L_env = env_triplet_loss(env[0::3], env[1::3], env[2::3])

        # adversarial (remove env info from spk)
        spk_rev = grad_reverse(spk)
        env_pred = env_disc(spk_rev)

        L_adv = env_triplet_loss(env_pred[0::3], env_pred[1::3], env_pred[2::3])

        # correlation
        L_corr = correlation_loss(spk, env)

        # total loss
        loss = L_spk + 0.3 * L_recon + 0.3 * L_env + 0.05 * L_adv + 0.05 * L_corr

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()


    print(f"""
    Epoch {epoch}: Total={total_loss:.2f}, Spk={L_spk:.2f}, Env={L_env:.2f}, Adv={L_adv:.2f}, Corr={L_corr:.2f}, Recon={L_recon:.2f}
    """)

torch.save({
    "model": model.state_dict(),
    "disentangler": disentangler.state_dict(),
    "spk_disc": spk_disc.state_dict(),
    "env_disc": env_disc.state_dict()
}, "results/checkpoints/gated_disentangler.pth")