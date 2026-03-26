import os
import torch
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import traceback

from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torchaudio

# ---------- CONFIG ----------
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "metadata.tsv")
SAVE_DIR = os.path.join(BASE_DIR, "checkpoints")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAMBDA = 0.02


# ---------- LOAD ----------
df = pd.read_csv(DATA_PATH, sep="\t")
df = df.dropna(subset=["path", "sentence"])

df = df[df["sentence"].str.len() > 2]
df = df[df["sentence"].str.len() < 200]

df = df.sample(n=200, random_state=42)


# ---------- MODEL ----------
print("Loading Whisper model...")

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)


# ---------- AUDIO ----------
def load_audio(path):
    speech, sr = sf.read(path)

    if len(speech.shape) > 1:
        speech = speech.mean(axis=1)

    if sr != 16000:
        speech = torchaudio.functional.resample(
            torch.tensor(speech),
            orig_freq=sr,
            new_freq=16000
        ).numpy()

    # normalize
    if np.max(np.abs(speech)) > 0:
        speech = speech / np.max(np.abs(speech))

    # 🔥 pad to 30 sec (REQUIRED for Whisper)
    target_len = 30 * 16000
    if len(speech) < target_len:
        speech = np.pad(speech, (0, target_len - len(speech)))
    else:
        speech = speech[:target_len]

    return speech.astype("float32")


# ---------- TRAIN ----------
model.train()
EPOCHS = 2

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}")

    group_losses = defaultdict(list)
    total_loss = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):

        try:
            speech = load_audio(row["path"])
            text = row["sentence"].lower()

            # ---------- AUDIO ----------
            inputs = processor(
                speech,
                sampling_rate=16000,
                return_tensors="pt"
            )

            input_features = inputs.input_features.to(DEVICE)

            # ---------- TEXT ----------
            label_ids = processor.tokenizer(
                text,
                return_tensors="pt"
            ).input_ids.to(DEVICE)

            # ---------- FORWARD ----------
            outputs = model(
                input_features=input_features,
                labels=label_ids
            )

            asr_loss = outputs.loss
            print(f"\nASR Loss: {asr_loss.item():.4f}")

            # ---------- FAIRNESS ----------
            group = row["gender"] if pd.notna(row["gender"]) else "unknown"
            group_losses[group].append(asr_loss.detach())

            fairness_loss = torch.tensor(0.0).to(DEVICE)

            if len(group_losses) > 1:
                valid_groups = [v for v in group_losses.values() if len(v) > 1]

                if len(valid_groups) > 1:
                    group_means = torch.stack([
                        torch.stack(v).mean() for v in valid_groups
                    ])
                    fairness_loss = torch.var(group_means)

                    if torch.isnan(fairness_loss):
                        fairness_loss = torch.tensor(0.0).to(DEVICE)

            # ---------- TOTAL ----------
            loss = asr_loss + LAMBDA * fairness_loss

            if torch.isnan(loss):
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        except Exception as e:
            print(f"\nError processing {row['path']}")
            traceback.print_exc()

    print(f"Epoch Loss: {total_loss:.4f}")


# ---------- SAVE ----------
os.makedirs(SAVE_DIR, exist_ok=True)
save_path = os.path.join(SAVE_DIR, "whisper_fair.pt")

torch.save(model.state_dict(), save_path)

print(f"\nSaved model → {save_path}")