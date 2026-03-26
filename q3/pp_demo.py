import os
import torch
import numpy as np
import soundfile as sf

from privacy_module import PrivacyVoiceModel


# ---------- Paths ----------
BASE_DIR = os.path.dirname(__file__)
AUDIO_DIR = os.path.join(BASE_DIR, "examples", "original")

# ---------- Load Audio ----------
def load_audio(path):
    waveform, sr = sf.read(path)

    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)

    waveform = torch.tensor(waveform, dtype=torch.float32)
    return waveform, sr


# ---------- Mel Filter ----------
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


# ---------- Audio → Mel ----------
def wav_to_mel(waveform):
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
    mel = torch.matmul(mel_fb, spec)
    mel = torch.log(mel + 1e-9)

    return mel


# ---------- Mel → Audio (Griffin-Lim) ----------
def mel_to_audio(mel, n_iter=32):
    mel = torch.exp(mel)

    # Inverse mel
    mel_fb_inv = torch.pinverse(mel_fb)
    spec = torch.matmul(mel_fb_inv, mel)

    spec = torch.clamp(spec, min=1e-9)
    magnitude = torch.sqrt(spec)

    # ---- Initialize random phase ----
    angle = torch.rand(magnitude.shape) * 2 * torch.pi
    complex_spec = torch.polar(magnitude, angle)

    window = torch.hann_window(400)

    for _ in range(n_iter):
        waveform = torch.istft(
            complex_spec,
            n_fft=400,
            hop_length=160,
            win_length=400,
            window=window
        )

        rebuilt = torch.stft(
            waveform,
            n_fft=400,
            hop_length=160,
            win_length=400,
            window=window,
            return_complex=True
        )

        phase = torch.angle(rebuilt)
        complex_spec = torch.polar(magnitude, phase)

    waveform = torch.istft(
        complex_spec,
        n_fft=400,
        hop_length=160,
        win_length=400,
        window=window
    )

    return waveform


# ---------- MAIN ----------
def main():
    # Load
    for file in os.listdir(AUDIO_DIR):
        
        INPUT_AUDIO = os.path.join(AUDIO_DIR, file)
            
        waveform, sr = load_audio(INPUT_AUDIO)

        # Convert to mel
        mel = wav_to_mel(waveform)
        mel = mel.unsqueeze(0)  # (1, 80, T)

        # Load model
        model = PrivacyVoiceModel()
        model.eval()

        # Style: example → female_young (2)
        style = torch.tensor([2])

        # Transform
        with torch.no_grad():
            out_mel = model(mel, style)

        out_mel = out_mel.squeeze(0)

        # Convert back to audio
        out_wave = mel_to_audio(out_mel)

        # Save
        sf.write(os.path.join("examples", "transformed", f"transformed_{file}"), out_wave.numpy(), sr)

        print("Saved transformed audio →", os.path.join("examples", "transformed", f"transformed_{file}"))


if __name__ == "__main__":
    main()