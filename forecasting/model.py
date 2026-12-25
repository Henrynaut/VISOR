"""Channel-independent recurrent streams with optional shared historical covariates."""

import torch
from torch import nn


class AttentionGRU(nn.Module):
    """Direct multi-step outputs. Each target sees its own history and covariates only."""

    def __init__(self, channels, covariates, hidden, horizon, lower_bound=None):
        super().__init__()
        self.channels = channels
        self.register_buffer("lower_bound", lower_bound)
        self.gru = nn.GRU(1 + covariates, hidden, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Parameter(torch.empty(channels, 2 * hidden, horizon))
        self.bias = nn.Parameter(torch.zeros(channels, horizon))
        nn.init.normal_(self.head, std=0.02)

    def forward(self, x):
        # x is standardized [batch, time, targets + covariates].
        b, length, _ = x.shape
        c = self.channels
        own = x[:, :, :c].transpose(1, 2).unsqueeze(-1)
        context = x[:, None, :, c:].expand(-1, c, -1, -1)
        streams = torch.cat((own, context), dim=-1).reshape(b * c, length, -1)
        states, last = self.gru(streams)
        weights = self.attention(states).softmax(dim=1)
        summary = (states * weights).sum(dim=1)
        encoded = torch.cat((summary, last[0]), dim=-1).reshape(b, c, -1)
        # Predict a correction to holding the last measurement constant.
        changes = torch.einsum("bcd,cdh->bch", encoded, self.head) + self.bias
        prediction = changes.transpose(1, 2) + x[:, -1:, :c]
        if self.lower_bound is None:
            return prediction
        # Magnitudes in the simulator have a zero floor in physical units.
        return torch.maximum(prediction, self.lower_bound)
