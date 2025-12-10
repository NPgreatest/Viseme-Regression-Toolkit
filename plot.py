import os
import glob
import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from pydub import AudioSegment

DATA_DIR = "./data/voices/"
CONVERTED_DIR = "./data/voices_fixed/"
OUTPUT_IMG = "dataset_visualization.png"

os.makedirs(CONVERTED_DIR, exist_ok=True)


def ensure_wav(path):
    """
    确保文件是标准 WAV：
    - 如果是标准 WAV，直接返回
    - 如果不是（如 MP3 假冒 WAV），自动转换为 PCM WAV
    """
    with open(path, "rb") as f:
        header = f.read(4)

    # WAV 必须以 RIFF 或 RIFX 开头
    if header in [b"RIFF", b"RIFX", b"RF64"]:
        return path  # 是真正 WAV

    # 否则自动转换
    print(f"🔄 Converting non-WAV file: {path}")
    audio = AudioSegment.from_file(path)
    new_path = os.path.join(CONVERTED_DIR, os.path.basename(path).replace(".wav", "_fixed.wav"))
    audio.export(new_path, format="wav")
    return new_path


def load_wav_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    data = []

    for f in files:
        try:
            fixed_path = ensure_wav(f)
            sr, audio = wav.read(fixed_path)

            if audio.ndim > 1:
                audio = audio[:, 0]  # 取单通道

            data.append((os.path.basename(f), sr, audio))

        except Exception as e:
            print(f"❌ Failed to read {f}: {e}")

    return data


def draw_dataset_overview(wavs):
    num = len(wavs)
    if num == 0:
        print("No WAV files found.")
        return

    fig = plt.figure(figsize=(16, 10))
    plt.suptitle("Voice Dataset Overview", fontsize=22)

    # ----------- 波形展示（最多6条）-----------
    rows = min(6, num)
    for i, (name, sr, audio) in enumerate(wavs[:rows]):
        t = np.linspace(0, len(audio)/sr, num=len(audio))
        ax = plt.subplot(4, 2, i+1)
        ax.plot(t, audio, linewidth=0.6)
        ax.set_title(f"{name} ({len(audio)/sr:.2f}s)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")

    # ----------- 时长分布图 -----------
    lengths = [len(a)/sr for _, sr, a in wavs]
    names = [name for name, _, _ in wavs]

    ax2 = plt.subplot(4, 1, 4)
    ax2.bar(range(num), lengths)
    ax2.set_xticks(range(num))
    ax2.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("Duration (s)")
    ax2.set_title("Audio Duration Comparison")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f"✅ Saved visualization to: {OUTPUT_IMG}")


if __name__ == "__main__":
    wavs = load_wav_files(DATA_DIR)
    draw_dataset_overview(wavs)
