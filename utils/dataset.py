# utils/dataset.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class VisemePseudoDataset(Dataset):
    """
    Load pseudo-label dataset:
    - mel:  (T, 80)
    - open: (T,)
    """

    def __init__(self, root="data/pseudo"):
        super().__init__()
        self.root = root

        self.mel_files = sorted([f for f in os.listdir(root) if f.endswith("_mel.npy")])
        self.open_files = sorted([f for f in os.listdir(root) if f.endswith("_open.npy")])

        assert len(self.mel_files) == len(self.open_files), "Mismatched mel/open counts"

        self.size = len(self.mel_files)
        print(f"[INFO] Loaded {self.size} training samples from {root}")

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        mel_path = os.path.join(self.root, self.mel_files[idx])
        open_path = os.path.join(self.root, self.open_files[idx])

        mel = np.load(mel_path)    # (T, 80)
        open_rate = np.load(open_path)  # (T,)

        mel = torch.tensor(mel, dtype=torch.float32)
        open_rate = torch.tensor(open_rate, dtype=torch.float32)

        return mel, open_rate
