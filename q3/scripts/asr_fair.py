import os

import pandas as pd
import torch
import soundfile as sf
from tqdm import tqdm
from jiwer import wer
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torchaudio
import numpy as np


# ---------- CONFIG ----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "metadata.tsv")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "whisper_fair.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Load Model ----------
print("Loading ASR model...")

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()


# ---------- Load Data ----------
df = pd.read_csv(DATA_PATH, sep="\t")

# clean
df = df.dropna(subset=["path", "sentence"])

# optional: limit for speed
df = df.sample(n=100, random_state=42)


# ---------- Audio Loader ----------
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
        sr = 16000

    return speech, sr


# ---------- Transcription ----------
def transcribe(path):
    speech, sr = load_audio(path)

    if max(abs(speech)) > 0:
        speech = speech / max(abs(speech))

    # 🔥 pad raw audio (CRITICAL)
    TARGET_LENGTH = 30 * 16000
    if len(speech) < TARGET_LENGTH:
        speech = np.pad(speech, (0, TARGET_LENGTH - len(speech)))

    inputs = processor(
        speech,
        sampling_rate=16000,
        return_tensors="pt"
    )

    input_features = inputs.input_features.to(DEVICE)

    with torch.no_grad():
        predicted_ids = model.generate(input_features)

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]

    return transcription.lower()



# ---------- Evaluation ----------
preds = []
refs = []
groups = []
results = []

print("Running ASR...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    try:
        pred = transcribe(row["path"])
        ref = row["sentence"].lower()

        preds.append(pred)
        refs.append(ref)

        # per-sample WER
        sample_wer = wer(ref, pred)

        # group label (gender)
        group = row["gender"] if pd.notna(row["gender"]) else "unknown"

        # store
        results.append({
            "path": row["path"],
            "reference": ref,
            "prediction": pred,
            "wer": sample_wer,
            "group": group
        })

        print(f"\nProcessed: {row['path']}")
        print(f"Reference: {ref}")
        print(f"Prediction: {pred}")
        print(f"Sample WER: {sample_wer:.4f}")  

    except Exception as e:
        print(f"Error processing {row['path']}: {e}")


# convert to df
res_df = pd.DataFrame(results)
print(res_df.columns)
print(res_df.head())

# overall WER
overall_wer = wer(res_df["reference"].tolist(), res_df["prediction"].tolist())

print("\n=== Overall WER ===")
print(overall_wer)

group_results = {}

for g in res_df["group"].unique():
    sub = res_df[res_df["group"] == g]

    if len(sub) > 0:
        group_results[g] = wer(sub["reference"].tolist(), sub["prediction"].tolist())

print("\n=== Group-wise WER ===")
for g, w in group_results.items():
    print(f"{g}: {w}")



res_df.to_csv(os.path.join(BASE_DIR, "plots", "asr_detailed_fair_results.csv"), index=False)

with open(os.path.join(BASE_DIR, "plots", "asr_fair_results.txt"), "w") as f:
    f.write(f"Overall WER: {overall_wer}\n\n")
    f.write("Group-wise WER:\n")
    for g, w in group_results.items():
        f.write(f"{g}: {w}\n")


# ---------- Group-wise WER ----------
group_results = {}

for g in set(groups):
    g_preds = [p for p, grp in zip(preds, groups) if grp == g]
    g_refs = [r for r, grp in zip(refs, groups) if grp == g]

    if len(g_preds) > 0:
        group_results[g] = wer(g_refs, g_preds)

print("\n=== Group-wise WER ===")
for g, w in group_results.items():
    print(f"{g}: {w}")


# ---------- Save Results ----------
results_path = os.path.join(BASE_DIR, "plots", "asr_fair_results.txt")

with open(results_path, "w") as f:
    f.write(f"Overall WER: {overall_wer}\n\n")
    f.write("Group-wise WER:\n")
    for g, w in group_results.items():
        f.write(f"{g}: {w}\n")

print(f"\nSaved results → {results_path}")