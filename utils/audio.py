import librosa
import numpy as np
import torch

def wav_to_mel(path, sr=16000, n_mels=80):
    wav, _ = librosa.load(path, sr=sr)

    mel = librosa.feature.melspectrogram(
        y=wav, sr=sr,
        n_fft=1024,
        hop_length=160,     # 10ms
        win_length=400,     # 25ms
        n_mels=n_mels
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = torch.tensor(mel_db).float().T   # (T, 80)

    return mel_db, wav
