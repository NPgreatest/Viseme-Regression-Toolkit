import numpy as np

def fallback_viseme_from_energy(wav, sr=16000, hop_length=160):
    # 10 ms per frame, same as mel frames
    frame_energy = []
    for i in range(0, len(wav), hop_length):
        frame = wav[i:i+hop_length]
        energy = np.sqrt(np.mean(frame**2)) if len(frame) > 0 else 0
        frame_energy.append(energy)

    e = np.array(frame_energy)
    if e.max() == 0:
        return [0] * len(e)

    # normalize to 0–4
    normalized = np.clip((e / e.max()) * 4, 0, 4)
    visemes = normalized.astype(int).tolist()
    return visemes
