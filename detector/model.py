"""LSTM autoencoder for telemetry-poisoning detection (TECHNICAL_SPEC.md section 3).

Design choices not fixed by the source paper (Alimohammadi et al.), documented
here per TECHNICAL_SPEC.md: 1 LSTM layer, 64 hidden units, reconstruction-error
scoring. seq_len=10 and the general reconstruction-error approach are the only
paper-derived choices.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SEQ_LEN = 10
N_FEATURES = 9  # backlog/latency/arrival-rate x 3 slices (slice-level telemetry, see spec deviation note)
HIDDEN_SIZE = 64


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        batch, seq_len, _ = x.shape
        _, (h_n, _) = self.encoder(x)
        # Repeat the final encoder hidden state as the decoder's input at every
        # step (standard "repeat vector" seq2seq autoencoder decoding scheme).
        decoder_input = h_n[-1].unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder(decoder_input)
        return self.output_layer(decoded)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sequence anomaly score: mean squared reconstruction error."""
        recon = self.forward(x)
        return ((recon - x) ** 2).mean(dim=(1, 2))
