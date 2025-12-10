# scripts/inference.py
import os
import numpy as np
import torch
import argparse
from utils.audio import wav_to_mel
from models.viseme_regression import VisemeRegressor
import scipy.ndimage as nd
import librosa


def smooth_open_rate(x):
    g = nd.gaussian_filter1d(x, sigma=2)
    alpha = 0.2
    ema = np.zeros_like(g)
    ema[0] = g[0]
    for i in range(1, len(g)):
        ema[i] = alpha * g[i] + (1 - alpha) * ema[i - 1]
    return ema


def open_rate_to_viseme(open_rate):
    open_rate = np.clip(open_rate, 0, 1)
    return (open_rate * 4).astype(int)


def resample_to_fps(open_rate, duration, fps):
    """
    Resample the predicted frames so that len = duration * fps
    """
    target_len = int(duration * fps)
    old_idx = np.linspace(0, 1, len(open_rate))
    new_idx = np.linspace(0, 1, target_len)
    return np.interp(new_idx, old_idx, open_rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=str, required=True)
    parser.add_argument("--output", type=str, default="out/viseme.npy")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    os.makedirs("out", exist_ok=True)

    print(f"[INFO] Loading audio {args.audio}")
    mel, wav = wav_to_mel(args.audio)
    mel_t = mel.unsqueeze(0)

    # Measure the actual audio duration (seconds)
    duration = librosa.get_duration(filename=args.audio)
    print(f"[INFO] Audio duration = {duration:.3f}s")

    print("[INFO] Loading model...")
    model = VisemeRegressor()
    model.load_state_dict(torch.load("models/viseme_regressor.pt", map_location="cpu"))
    model.eval()

    print("[INFO] Predicting open-rate...")
    with torch.no_grad():
        pred = model(mel_t)[0].cpu().numpy()

    print("[INFO] Smoothing...")
    open_rate = smooth_open_rate(pred)

    print("[INFO] Resampling to match video FPS...")
    open_rate = resample_to_fps(open_rate, duration, args.fps)

    viseme = open_rate_to_viseme(open_rate)

    print(f"[INFO] Final viseme frames = {len(viseme)} (should be ~ duration*fps={duration*args.fps:.1f})")

    np.save(args.output, viseme)
    print(f"[INFO] Saved viseme → {args.output}")


if __name__ == "__main__":
    main()
