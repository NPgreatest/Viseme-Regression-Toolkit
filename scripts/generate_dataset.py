# scripts/generate_dataset.py
import os
import numpy as np
import librosa
from glob import glob
from tqdm import tqdm

OUT_DIR = "data/pseudo"
os.makedirs(OUT_DIR, exist_ok=True)

# ===============================
# Step 1: Compute basic open-rate
# ===============================
def compute_open_rate(audio, sr):
    """
    Mouth opening estimated from energy (RMS)
    Normalized to 0–1
    """
    frame = int(0.04 * sr)
    hop = int(0.01 * sr)

    rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop)[0]

    # normalize to 0~1
    rms = (rms - rms.min()) / (rms.max() - rms.min() + 1e-9)
    return rms


# ===============================
# Step 2: Mel extraction
# ===============================
def mel_from_audio(audio, sr):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=int(0.01 * sr),
        n_mels=80,
        fmin=50,
        fmax=8000
    )
    mel = librosa.power_to_db(mel).T
    return mel


# ===============================
# Step 3: Enhanced viseme mapping
# ===============================
def enhance_open_rate(open_rate):
    """
    Core function used to enhance the mouth-dynamics range:
    1. sqrt stretch for wider dynamics
    2. jitter to make the curve smoother and more continuous
    3. boost wide-mouth category (class 4) to avoid scarcity
    """

    # --- (1) Stretch dynamic range with sqrt ---
    enhanced = np.sqrt(open_rate)

    # --- (2) Add random jitter for smoother transitions ---
    noise = np.random.normal(scale=0.05, size=len(enhanced))
    enhanced = enhanced + noise
    enhanced = np.clip(enhanced, 0, 1)

    return enhanced


def enforce_balanced_visemes(viseme):
    """
    Increase the count of class 4 if it is under-represented,
    which helps when TTS energy spans a narrow range.
    """
    unique, counts = np.unique(viseme, return_counts=True)
    count_dict = dict(zip(unique, counts))

    # Boost class 4 if it is scarce
    if count_dict.get(4, 0) < 10:
        idx = np.random.choice(len(viseme), size=20)
        viseme[idx] = 4

    return viseme


# ===============================
# Step 4: main dataset builder
# ===============================
def main():
    wavs = sorted(glob("data/voices/*.wav"))
    print(f"[INFO] Found {len(wavs)} wav files")

    for idx, path in enumerate(tqdm(wavs, desc="Generating pseudo dataset")):
        audio, sr = librosa.load(path, sr=16000)

        # mel
        mel = mel_from_audio(audio, sr)
        T = mel.shape[0]

        # base open-rate
        open_rate = compute_open_rate(audio, sr)

        # pad open-rate if needed
        if len(open_rate) < T:
            open_rate = np.pad(open_rate, (0, T - len(open_rate)))
        else:
            open_rate = open_rate[:T]

        # enhanced open-rate
        open_enhanced = enhance_open_rate(open_rate)

        # convert to viseme classes 0~4
        viseme = (open_enhanced * 4).astype(int)
        viseme = np.clip(viseme, 0, 4)

        # enforce category balance
        viseme = enforce_balanced_visemes(viseme)

        # save files
        base = f"{OUT_DIR}/sample_{idx:04d}"
        np.save(base + "_mel.npy", mel)
        np.save(base + "_open.npy", open_enhanced)
        np.save(base + "_viseme.npy", viseme)

        print(f"[OK] {base}: Frames={T}")

    print("\n[INFO] Dataset generation complete.\n")


if __name__ == "__main__":
    main()
