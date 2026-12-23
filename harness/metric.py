"""W-bMAE per recording, then the average of the seen and the unseen group."""

import functools

import numpy as np
import pandas as pd

from harness.official import BIN_EDGES, BIN_WEIGHTS, binned_mae, group_scores

wbmae = functools.partial(binned_mae, bin_edges=BIN_EDGES, bin_weights=BIN_WEIGHTS)


def recording_scores(y_true, y_pred, rec):
    names, codes = np.unique(np.asarray(rec).astype(str), return_inverse=True)
    scores = group_scores(wbmae, np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64), codes)
    return pd.Series(scores, index=pd.Index(names, name="rec"), name="wbmae")


def summarize(table):
    """``table``: one row per evaluated recording, with its ``wbmae`` and its ``group``."""
    if table.wbmae.isna().any() or set(table.group) != {"seen", "unseen"}:
        raise ValueError("every row needs a score, and both groups, 'seen' and 'unseen', have to be there")
    means = {g: float(t.wbmae.mean()) for g, t in table.groupby("group")}
    return {"score": float(np.mean(list(means.values()))), **means}
