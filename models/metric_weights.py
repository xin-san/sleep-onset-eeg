"""The metric written as per-window weights, for training and decoding. Scoring uses the official code."""

import numpy as np
import torch

from harness.data import WIN_S
from harness.official import BIN_EDGES, BIN_WEIGHTS

EDGES = BIN_EDGES[1:-1]
CAP = BIN_EDGES[-1]


def window_weights(y):
    """Weights w of one stream's targets ``y``: its score is sum(w * |p - y|), and sum(w) = 1."""
    band = np.digitize(y, EDGES)
    counts = np.bincount(band, minlength=len(BIN_WEIGHTS))
    total = sum(w for w, c in zip(BIN_WEIGHTS, counts) if c)
    return np.asarray(BIN_WEIGHTS)[band] / counts[band] / total


def hypothetical_weight(t, v):
    """The weight of the window that ends ``t`` s into a stream if sleep onset comes ``v`` s after that."""
    windows = torch.floor((t + v) / WIN_S + 1e-6)[..., None]
    first = torch.tensor(BIN_EDGES[:-1]) / WIN_S
    size = torch.tensor([*BIN_EDGES[1:-1], torch.inf]) / WIN_S - first
    counts = (windows - first).clamp(min=0.0).minimum(size)
    w = torch.tensor(BIN_WEIGHTS)
    band = torch.bucketize(v.contiguous(), torch.tensor(EDGES), right=True)
    n = counts.gather(-1, band[..., None])[..., 0]
    return w[band] / n.clamp(min=1.0) / ((counts > 0) * w).sum(-1).clamp(min=1.0)
