# models/viseme_regression.py
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Simple 1D CNN block"""
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=p),
            nn.BatchNorm1d(out_ch),
            nn.ReLU()
        )
    def forward(self, x):
        return self.conv(x)


class VisemeRegressor(nn.Module):
    """
    Core model for approach A:
    Input: mel (B, T, 80)
    Output: open_rate (B, T)
    """
    def __init__(self, n_mels=80, hidden=128, gru_layers=2):
        super().__init__()

        # CNN feature extractor
        self.cnn = nn.Sequential(
            ConvBlock(n_mels, 128),
            ConvBlock(128, 128),
            ConvBlock(128, 128),
        )

        # BiGRU
        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Regression Head
        self.out = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),   # Output one continuous value
            nn.Sigmoid()            # Restrict to 0–1
        )

    def forward(self, mel):
        """
        mel: (B, T, 80)
        """
        # CNN expects channel-first tensors: (B, C, T)
        x = mel.transpose(1, 2)      # (B, 80, T)
        x = self.cnn(x)              # (B, 128, T)
        x = x.transpose(1, 2)        # (B, T, 128)

        # RNN
        x, _ = self.rnn(x)           # (B, T, hidden*2)

        # Regression per frame
        out = self.out(x)            # (B, T, 1)
        out = out.squeeze(-1)        # (B, T)

        return out
