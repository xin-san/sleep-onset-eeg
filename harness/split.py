"""Participant-grouped folds with the two groups of the sealed test.

``unseen``: all recordings of people who are not in ``train``. ``seen``: one recording each of people
whose other recordings are in ``train``. Only the public training split is used."""

from dataclasses import dataclass

import numpy as np

from harness import data


@dataclass(frozen=True)
class Fold:
    index: int
    train: tuple
    seen: tuple
    unseen: tuple

    def groups(self):
        return {**dict.fromkeys(self.seen, "seen"), **dict.fromkeys(self.unseen, "unseen")}


def make_folds(n_folds=5, seed=0):
    idx = data.load_index()
    pool = idx[idx.split == "train"]
    counts = pool.groupby("subject").size()
    rng = np.random.default_rng(seed)

    group_of = {}
    for count in sorted(counts.unique()):
        for s in rng.permutation(sorted(counts.index[counts == count])):
            group_of[s] = len(group_of) % n_folds
    recs_of = {s: sorted(g.rec) for s, g in pool.groupby("subject")}
    seen_pick = {s: recs[rng.integers(len(recs))] for s, recs in sorted(recs_of.items()) if len(recs) >= 2}

    folds = []
    for k in range(n_folds):
        unseen = sorted(r for s, recs in recs_of.items() if group_of[s] == k for r in recs)
        seen = sorted(r for s, r in seen_pick.items() if group_of[s] == (k + 1) % n_folds)
        train = sorted(set(pool.rec) - set(unseen) - set(seen))
        folds.append(Fold(k, tuple(train), tuple(seen), tuple(unseen)))
    return folds
