"""Causal GRU over window features: a distribution over the time left, decoded for the metric."""

import math
from functools import lru_cache

import torch
from torch import nn

from harness.data import WIN, WIN_S
from models.features import N_FEATURES, window_features
from models.metric_weights import CAP, EDGES, hypothetical_weight

BIN_S = 30
N_CLASSES = 50        # up to 1500 s, the latest onset in the data
SUPPORT = N_CLASSES * BIN_S
MAX_WINDOWS = 720     # the decoding weights hardly change after an hour
MAX_UV = 1.0e6


class Net(nn.Module):
    def __init__(self, hidden=96, input_dropout=0.1, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(input_dropout), nn.Linear(2 * N_FEATURES + 2, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, N_CLASSES + 1 + len(EDGES))
        with torch.no_grad():
            self.head.bias[N_CLASSES] = math.log(35.0 / (CAP - 35.0))

    def forward(self, x, h=None):
        """Class logits, state, and two outputs that only the training loss uses: the time left in
        seconds, and logits of "less than 40 / 90 / 300 s left"."""
        out, h = self.gru(self.inp(x), h)
        logits, seconds, near = self.head(self.drop(out)).split([N_CLASSES, 1, len(EDGES)], dim=-1)
        return logits, h, CAP * torch.sigmoid(seconds[..., 0]), near


def standardise(f, mu, sd):
    return ((f - mu) / sd).clamp(-6.0, 6.0)


def clock(k):
    return torch.stack([k / 120.0, torch.log1p(k) / 5.0], dim=-1)


def sequence_inputs(z):
    """Inputs of a whole stream: features, features minus their running mean, and the time so far."""
    k = torch.arange(len(z), dtype=z.dtype)
    return torch.cat([z, z - z.cumsum(0) / (k + 1)[:, None], clock(k)], dim=1)


def onset_class(left):
    return (left / BIN_S).floor().clamp(0, N_CLASSES - 1).long()


@lru_cache(maxsize=1)
def _decoding_weights():
    t = WIN_S * (torch.arange(MAX_WINDOWS, dtype=torch.float32) + 1.0)
    left = torch.arange(SUPPORT, dtype=torch.float32)
    return hypothetical_weight(t[:, None], left.expand(MAX_WINDOWS, SUPPORT)).to(torch.float64)


def decode(p, k):
    """Answer in seconds for the class probabilities ``p`` (..., N_CLASSES) of the windows ``k``.

    Every possible second of sleep onset is weighted by what the metric would give this window if it
    were true. The median of that distribution minimises the expected error."""
    w = _decoding_weights()[k.clamp(max=MAX_WINDOWS - 1)]
    cum = (p.to(torch.float64).repeat_interleave(BIN_S, -1) * w).cumsum(-1)
    return (cum < 0.5 * cum[..., -1:]).sum(-1).clamp(max=CAP).to(torch.float32)


class StreamGRU:
    """The ensemble as the evaluator uses it: one window per ``predict`` call."""

    def __init__(self, mu, sd, nets):
        self.mu, self.sd = mu, sd
        self.nets = [net.eval() for net in nets]
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.sum = torch.zeros_like(self.mu)
        self.h = [None] * len(self.nets)

    @torch.no_grad()
    def predict(self, X):
        return torch.stack([self._step(x) for x in X])

    def _step(self, x):
        if tuple(x.shape) != (4, WIN):
            raise ValueError(f"window of shape {tuple(x.shape)}, expected (4, {WIN})")
        x = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp(-MAX_UV, MAX_UV)
        z = standardise(window_features(x[None])[0], self.mu, self.sd)
        self.sum = self.sum + z
        k = torch.tensor(self.k)
        inputs = torch.cat([z, z - self.sum / (self.k + 1), clock(k)])[None, None]
        p = []
        for j, net in enumerate(self.nets):
            logits, self.h[j], *_ = net(inputs, self.h[j])
            p.append(torch.softmax(logits[0, 0], dim=-1))
        self.k += 1
        return decode(torch.stack(p).mean(0), k)
