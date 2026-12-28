import ast
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from benchmark_utils.data import make_loader

from harness import data, evaluate, metric, official, provenance, split, streaming

needs_data = pytest.mark.skipif(not any(Path(os.environ.get("DATASET_DIR", ".")).glob("sub-*")),
                                reason="needs the dataset, see Usage in the README")


class Const:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return torch.full((len(X),), self.value)


class FirstSample:
    def predict(self, X):
        return X[:, 0, 0].double()


class FakeRec:
    """Window i of recording k is filled with 1000 k + i."""

    def __init__(self, k, n):
        self.rec, self.k, self.n = f"sub-{k:03d}", k, n

    def stream_windows(self, start_s=0.0):
        X = np.zeros((self.n, 4, 640), dtype=np.float32)
        X += (1000 * self.k + np.arange(self.n, dtype=np.float32))[:, None, None]
        start = np.arange(self.n) * 5.0
        return X, data.window_targets(5.0 * self.n, start), start


def some_recordings(n):
    recs = data.recordings("train")
    return recs[::len(recs) // n][:n]


# metric

def test_bins_are_those_of_the_official_objective():
    tree = ast.parse((Path(official.PATH) / "tracks/sleep_onset/objective.py").read_text())
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "") in ("BIN_EDGES", "BIN_WEIGHTS")}
    assert values == {"BIN_EDGES": official.BIN_EDGES, "BIN_WEIGHTS": official.BIN_WEIGHTS}


def test_wbmae_by_hand():
    y, p = np.array([10.0, 50.0, 100.0, 600.0]), np.array([20.0, 50.0, 130.0, 500.0])
    assert metric.wbmae(y, p) == pytest.approx((10 * 10 + 5 * 0 + 3 * 30 + 1 * 100) / 19)


def test_groups_are_averaged_not_pooled():
    table = pd.DataFrame({"wbmae": [10.0, 20.0, 40.0], "group": ["seen", "seen", "unseen"]})
    assert metric.summarize(table) == {"score": 27.5, "seen": 15.0, "unseen": 40.0}
    for bad in (table.assign(wbmae=np.nan), table.assign(group="val"), table[:2]):
        with pytest.raises(ValueError):
            metric.summarize(bad)


# streams

@pytest.mark.parametrize("onset,n,last", [(60.0, 12, 0.0), (62.5, 12, 2.5), (1367.5078125, 273, 2.5078125), (4.9, 0, None)])
def test_window_count_and_targets(onset, n, last):
    assert data.n_stream_windows(onset) == n
    y = data.window_targets(onset, np.arange(n) * 5.0)
    if n:
        assert y[-1] == pytest.approx(last) and y.max() <= 600.0 and np.all(np.diff(y) <= 0)


@needs_data
def test_stream_windows_are_the_right_samples():
    for rec in some_recordings(6):
        sig = rec.signal()
        for s0 in (0.0, 2.5, 7.123456, 180.0):
            X, y, start = rec.stream_windows(s0)
            assert len(X) == len(y) == len(start) == int((rec.n2_onset - s0) // 5)
            for j in (0, len(start) // 2, len(start) - 1):
                first = round((s0 + 5 * j) * 128)
                assert np.array_equal(X[j], sig[:, first:first + 640])
                assert y[j] == pytest.approx(min(rec.n2_onset - s0 - 5 * (j + 1), 600.0))
            assert 0.0 <= y[-1] < 5.0
        X, y, start = rec.stream_windows(rec.n2_onset + 60.0)
        assert len(X) == 1 and y[0] == 0.0 and start[0] == rec.n2_onset - 5.0
        for bad in (-1.0, float("nan")):
            with pytest.raises(ValueError):
                rec.stream_windows(bad)


@needs_data
def test_signals_are_the_files_in_microvolts():
    rec = data.recordings()[0]
    signal = data._read_raw(*rec.rec.split("_"))
    assert np.array_equal(signal, rec.signal()) and 1 < np.median(np.abs(signal)) < 1000


@needs_data
def test_an_incomplete_dataset_is_refused(monkeypatch, tmp_path):
    (tmp_path / "sub-001").symlink_to(data.dataset_dir() / "sub-001")
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="expected 540"):
        data._index.__wrapped__()


@needs_data
def test_signal_cache_must_match_the_dataset():
    sig, meta = data._signals()
    idx = data.load_index()
    data._check_cache(sig.shape, meta, idx)
    moved, swapped = meta.copy(), meta.copy()
    moved.iloc[1, moved.columns.get_loc("offset")] = 0
    swapped.iloc[[0, 1]] = swapped.iloc[[1, 0]].to_numpy()
    for shape, m, i in ((sig.shape, moved, idx), (sig.shape, swapped, idx), (sig.shape, meta, idx.iloc[1:]),
                        ((4, sig.shape[1] - 1), meta, idx)):
        with pytest.raises(RuntimeError):
            data._check_cache(shape, m, i)


# streaming

def test_every_recording_gets_a_fresh_copy_and_ordered_windows():
    log = []

    class Recorder:
        count = resets = 0

        def reset_state(self):
            self.resets += 1

        def predict(self, X):
            assert tuple(X.shape) == (1, 4, 640) and X.dtype == torch.float32 and self.resets == 1
            assert torch.is_grad_enabled()
            self.count += 1
            log.append(float(X[0, 0, 0]))
            return torch.tensor([float(self.count)])

    model, recs = Recorder(), [FakeRec(2, 3), FakeRec(3, 5), FakeRec(1, 1)]
    df = streaming.predict(model, recs)
    assert list(df.y_pred) == [1, 2, 3, 1, 2, 3, 4, 5, 1]
    assert log == [2000, 2001, 2002, 3000, 3001, 3002, 3003, 3004, 1000]
    assert list(df.rec) == [r.rec for r in recs for _ in range(r.n)]
    assert model.count == model.resets == 0


def test_bad_predictions_are_rejected_and_none_is_clamped():
    class TwoValues:
        def predict(self, X):
            return torch.zeros(2)

    for model in (Const(float("nan")), TwoValues()):
        with pytest.raises(ValueError):
            streaming.predict(model, [FakeRec(1, 2)])
    assert list(streaming.predict(Const(700.0), [FakeRec(1, 2)]).y_pred) == [700.0, 700.0]


def test_a_model_cannot_see_the_stream_length():
    """Same answers as with the organisers' loader for a model that reads the storage behind X."""
    class Peek:
        def predict(self, X):
            return torch.tensor([float(X.untyped_storage().nbytes())])

    recs = [FakeRec(1, 12), FakeRec(2, 7)]
    X, y = (np.concatenate([r.stream_windows()[i] for r in recs]) for i in (0, 1))
    loader = make_loader(X, y, batch_size=1, record_id=np.repeat([0, 1], [12, 7]), onset=np.r_[:12, :7])
    _, theirs, _ = official.predict_streams(Peek(), loader)
    ours = streaming.predict(Peek(), recs).y_pred
    assert set(ours) == {4 * 640 * 4} and np.array_equal(ours, np.asarray(theirs, dtype=float).reshape(-1))


@needs_data
def test_predictions_and_scores_stay_with_their_recording():
    recs = some_recordings(6)
    names = [recs[i].rec for i in (4, 0, 5, 2, 1, 3)]
    groups = dict(zip(names, ["seen", "unseen"] * 3))
    preds, scores = evaluate.evaluate(FirstSample(), groups, 180)
    assert list(dict.fromkeys(preds.rec)) == names and scores.group.to_dict() == groups
    for r in recs:
        X, y, start = r.stream_windows(180.0)
        mine = preds[preds.rec == r.rec]
        assert np.array_equal(mine.y_pred, X[:, 0, 0].astype(float)) and np.array_equal(mine.start, start)
        assert scores.wbmae[r.rec] == pytest.approx(metric.wbmae(y, X[:, 0, 0].astype(float)))


# folds and runs

@needs_data
def test_folds():
    folds, idx = split.make_folds(), data.load_index()
    assert zlib.crc32(repr(folds).encode()) == 1381706979
    subject, pool = dict(zip(idx.rec, idx.subject)), set(idx.rec[idx.split == "train"])
    for f in folds:
        train, seen, unseen = set(f.train), set(f.seen), set(f.unseen)
        assert train | seen | unseen == pool and len(train) + len(seen) + len(unseen) == len(pool) == 500
        people = {subject[r] for r in train}
        assert not {subject[r] for r in unseen} & people
        assert {subject[r] for r in seen} <= people and len({subject[r] for r in seen}) == len(seen)
    assert sorted(r for f in folds for r in f.unseen) == sorted(pool)


@needs_data
def test_run_cv_trains_and_scores_every_fold_on_its_own(out, clean_code):
    got = {}

    def fit_fn(train, fold):
        got[fold] = tuple(r.rec for r in train)
        return Const(30.0 + 10.0 * fold)

    s = evaluate.run_cv(fit_fn, "test", {})
    onset, folds = {r.rec: r.n2_onset for r in data.recordings()}, split.make_folds()
    assert got == {f.index: f.train for f in folds} and s["problems"] == []
    for start_s in (0, 180):
        tables = [pd.read_csv(out / f"scores-start{start_s}-fold{f.index}.csv") for f in folds]
        for f, t in zip(folds, tables):
            assert dict(zip(t.rec, t.group)) == f.groups()
            for rec, score in list(zip(t.rec, t.wbmae))[::7]:
                first = min(start_s, onset[rec] - 5.0)
                y = data.window_targets(onset[rec], first + np.arange(data.n_stream_windows(onset[rec] - first)) * 5.0)
                assert score == pytest.approx(metric.wbmae(y, np.full(len(y), 30.0 + 10.0 * f.index)))
        t = pd.concat(tables)
        means = [t.wbmae[t.group == g].mean() for g in ("seen", "unseen")]
        assert s["scores"][str(start_s)]["score"] == pytest.approx(np.mean(means))


@needs_data
def test_a_partial_run_is_unverified(out, clean_code):
    s = evaluate.run_cv(lambda train, fold: Const(35.0), "test", {}, folds=[0])
    assert "scores" not in s and s["problems"] == ["only folds [0] ran"] and s["unverified"]["0"]["score"] > 0


@needs_data
def test_uncommitted_code_is_unverified(out, monkeypatch):
    states = iter([{"commit": "a" * 40, "problems": []}, {"commit": "a" * 40, "problems": ["not in the commit: x.py"]}])
    monkeypatch.setattr(provenance, "code_state", lambda: next(states))
    s = evaluate.run_cv(lambda train, fold: Const(35.0), "test", {}, starts=(0,))
    assert "scores" not in s and s["problems"] == ["not in the commit: x.py"]


@needs_data
def test_a_commit_during_the_run_is_unverified(out, monkeypatch):
    states = iter([{"commit": "a" * 40, "problems": []}, {"commit": "b" * 40, "problems": []}])
    monkeypatch.setattr(provenance, "code_state", lambda: next(states))
    s = evaluate.run_cv(lambda train, fold: Const(35.0), "test", {}, starts=(0,))
    assert "scores" not in s and s["problems"] == ["commit changed during the run: aaaaaaa -> bbbbbbb"]


def test_official_repo_must_be_pinned_and_unmodified(monkeypatch):
    official.check(official.PATH)
    for state in ((official.COMMIT, [" M benchmark_utils/metrics.py"]), ("0000000", [])):
        monkeypatch.setattr(official, "_state", lambda path, state=state: state)
        with pytest.raises(RuntimeError):
            official.check(official.PATH)
