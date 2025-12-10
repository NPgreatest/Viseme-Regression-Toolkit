# scripts/inspect_dataset.py
import os
import numpy as np
from glob import glob
from collections import Counter

ROOT = "data/pseudo"

def inspect_group(idx):
    base = f"{ROOT}/sample_{idx:04d}"

    mel_path = base + "_mel.npy"
    open_path = base + "_open.npy"
    vis_path = base + "_viseme.npy"

    if not os.path.exists(mel_path):
        return None

    mel = np.load(mel_path)
    open_rate = np.load(open_path)
    viseme = np.load(vis_path)

    info = {
        "idx": idx,
        "mel_shape": mel.shape,
        "frames": mel.shape[0],
        "open_min": float(open_rate.min()),
        "open_max": float(open_rate.max()),
        "open_mean": float(open_rate.mean()),
        "viseme_counts": dict(Counter(viseme.tolist())),
    }
    return info


def main():
    mel_files = sorted(glob(f"{ROOT}/*_mel.npy"))
    n = len(mel_files)

    print(f"[INFO] Found {n} pseudo samples.\n")

    for i in range(n):
        info = inspect_group(i)
        if info is None:
            continue

        print(f"=== sample_{i:04d} ===")
        print(f"Frames: {info['frames']}")
        print(f"Mel shape: {info['mel_shape']}")
        print(f"Open-rate min/max/mean: {info['open_min']:.4f} / {info['open_max']:.4f} / {info['open_mean']:.4f}")
        print(f"Viseme histogram: {info['viseme_counts']}")
        print("-" * 40)


if __name__ == "__main__":
    main()
