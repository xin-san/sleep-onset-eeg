"""Feeds recordings to a model one window at a time, through the organisers' ``predict_streams``."""

import numpy as np
import pandas as pd
import torch

from harness.official import predict_streams


class StreamLoader:
    """One window per batch, each copied into its own storage: through a view of the whole stream a
    model could read later windows, or count them."""

    def __init__(self, recordings, start_s=0.0):
        self.recordings, self.start_s = recordings, start_s

    def __iter__(self):
        for i, recording in enumerate(self.recordings):
            X, y, start = recording.stream_windows(self.start_s)
            for j in range(len(y)):
                info = {"stream_id": torch.tensor([i]), "record_id": torch.tensor([i]),
                        "onset": torch.tensor([start[j]], dtype=torch.float64)}
                yield torch.tensor(X[j:j + 1]), torch.tensor(y[j:j + 1], dtype=torch.float32), info


def predict(model, recordings, start_s=0.0):
    """One row per window: rec, start, y_true, y_pred."""
    y_true, y_pred, info = predict_streams(model, StreamLoader(recordings, start_s))
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(y_pred) != len(info["stream_id"]):
        raise ValueError("predict(X) must return one value per window")
    if not np.isfinite(y_pred).all():
        raise ValueError("non-finite predictions")
    names = np.array([r.rec for r in recordings])
    return pd.DataFrame({"rec": names[np.asarray(info["stream_id"], dtype=np.int64)],
                         "start": np.asarray(info["onset"], dtype=np.float64),
                         "y_true": np.asarray(y_true, dtype=np.float64).reshape(-1), "y_pred": y_pred})
