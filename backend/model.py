import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """Encoder squeezes the whole window into a small latent vector; decoder rebuilds it.

    The old model had hidden size 8 > input size 4 and no bottleneck, so it could just copy
    its input and reconstruct everything well, which hides anomalies.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        _, (h, _) = self.encoder(x)                       # h: (1, batch, hidden)
        z = self.to_latent(h[-1])                         # (batch, latent)
        z = z.unsqueeze(1).repeat(1, seq_len, 1)          # (batch, seq, latent)
        decoded, _ = self.decoder(z)
        return self.output(decoded)
