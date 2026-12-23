import copy

import numpy as np
import pytest
import torch

from harness import data, metric
from models import features, gru, train
from models.metric_weights import hypothetical_weight, window_weights

CFG = {"nets": 2, "hidden": 8, "input_dropout": 0.1, "dropout": 0.2, "lr": 2e-3, "weight_decay": 1e-2,
       "epochs": 2, "min_epochs": 0, "batch": 4, "cuts": 2, "start_s": (90, 300), "seed": 0}


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return gru.StreamGRU(torch.zeros(features.N_FEATURES), torch.ones(features.N_FEATURES),
                         [gru.Net(hidden=8) for _ in range(2)])


def noise(n, seed=0):
    return torch.randn(n, 4, 640, generator=torch.Generator().manual_seed(seed)) * 20


def stream(model, X):
    model.reset_state()
    return torch.cat([model.predict(x[None]) for x in X])


@pytest.mark.parametrize("onset", [35.0, 87.0, 300.0, 1367.5])
def test_window_weights_reproduce_the_official_metric(onset):
    y = data.window_targets(onset, np.arange(data.n_stream_windows(onset)) * 5.0)
    p = np.random.default_rng(0).uniform(0, 600, len(y))
    w = window_weights(y)
    assert w.sum() == pytest.approx(1.0)
    assert (w * np.abs(p - y)).sum() == pytest.approx(metric.wbmae(y, p))
    end = 5.0 * (np.arange(len(y)) + 1)
    assert np.allclose(hypothetical_weight(torch.tensor(end), torch.tensor(onset - end)), w)


def test_decode_minimises_the_expected_metric():
    p = torch.softmax(torch.randn(6, gru.N_CLASSES, generator=torch.Generator().manual_seed(1)) * 2, -1)
    v = torch.arange(gru.SUPPORT, dtype=torch.float32)
    size = torch.bincount(gru.onset_class(v)).double()
    for i, k in enumerate((0, 3, 17, 40, 90, 250)):
        density = p[i].double()[gru.onset_class(v)] / size[gru.onset_class(v)]
        cost = density * hypothetical_weight(torch.full_like(v, 5.0 * (k + 1)), v).double()
        loss = [(cost * (a - v.clamp(max=600)).abs()).sum() for a in range(601)]
        answer = int(gru.decode(p[i], torch.tensor(k)))
        assert loss[answer] == pytest.approx(float(min(loss)), rel=1e-9)


def test_streaming_equals_the_sequence_computation():
    X, model = noise(40), tiny_model()
    with torch.no_grad():
        x = gru.sequence_inputs(gru.standardise(features.window_features(X), model.mu, model.sd))
        p = torch.stack([torch.softmax(net(x[None])[0][0], -1) for net in model.nets]).mean(0)
        whole = gru.decode(p, torch.arange(len(X)))
    assert (stream(model, X) - whole).abs().max() <= 1.0


def test_model_is_causal_resets_and_copies():
    X, model = noise(20), tiny_model()
    first = stream(model, X)
    changed = X.clone()
    changed[12:] = noise(8, seed=5) * 3
    assert torch.equal(stream(model, changed)[:12], first[:12])
    assert torch.equal(stream(model, X), first)
    twin = copy.deepcopy(model)
    twin.reset_state()
    model.predict(X[:1])
    assert twin.k == 0 and model.k == len(X) + 1


def test_features_follow_a_left_right_swap():
    X = noise(5)
    f, swapped = features.window_features(X), features.window_features(X[:, [3, 2, 1, 0]])
    n = len(features.FINE)
    assert f.shape == (5, features.N_FEATURES)
    for a, b in ((0, 3), (1, 2), (4, 4), (5, 5)):
        assert torch.allclose(f[:, a * n:(a + 1) * n], swapped[:, b * n:(b + 1) * n], atol=1e-4)


def test_bad_samples_give_finite_answers():
    X = noise(4)
    X[1] = float("nan")
    X[2] = 0.0
    X[3, 0] = float("inf")
    out = stream(tiny_model(), X)
    assert torch.isfinite(out).all() and ((out >= 0) & (out <= 600)).all()
    with pytest.raises(ValueError):
        tiny_model().predict(torch.zeros(1, 4, 100))


class Synthetic:
    """The signal's amplitude tells how much time is left; the onset identifies the participant."""

    def __init__(self, i, subject=None):
        self.rec = f"rec-{i:03d}"
        self.subject = subject or self.rec
        self.n2_onset = 400.0 + 5.0 * i

    def stream_windows(self, start_s=0.0):
        start = start_s + np.arange(data.n_stream_windows(self.n2_onset - start_s)) * 5.0
        left = self.n2_onset - start - 5.0
        noise = np.random.default_rng(int(self.n2_onset)).normal(size=(len(start), 4, 640))
        return (noise * np.exp(left / 200.0)[:, None, None]).astype(np.float32), left.clip(0, 600), start


def test_training_is_deterministic():
    recs = [Synthetic(i) for i in range(8)]
    a, b = train.fit(recs, CFG), train.fit(recs, CFG)
    assert all(torch.equal(p, q) for m, n in zip(a.nets, b.nets) for p, q in zip(m.parameters(), n.parameters()))


def test_training_learns():
    recs = [Synthetic(i) for i in range(24)]
    model = train.fit(recs[:20], {**CFG, "hidden": 32, "epochs": 12, "lr": 1e-2})
    errors, constant = [], []
    for r in recs[20:]:
        X, y, _ = r.stream_windows(100.0)
        errors.append(metric.wbmae(y, stream(model, torch.from_numpy(X)).numpy()))
        constant.append(metric.wbmae(y, np.full(len(y), 35.0)))
    assert np.mean(errors) < 0.5 * np.mean(constant)


def test_random_starts_leave_room_before_sleep_onset(monkeypatch):
    recs, starts = [Synthetic(i) for i in range(-60, -40)], []
    real = Synthetic.stream_windows
    monkeypatch.setattr(Synthetic, "stream_windows", lambda r, s=0.0: starts.append((s, r.n2_onset)) or real(r, s))
    monkeypatch.setattr(train, "_train_one", lambda tr, va, cfg, seed: gru.Net(cfg["hidden"]))
    train.fit(recs, CFG)
    cuts = [(s, onset) for s, onset in starts if s > 0]
    assert len(cuts) == 40 and all(90 <= s < onset - 5 for s, onset in cuts)


def test_early_stopping_uses_held_out_participants(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "_train_one", lambda tr, va, cfg, seed: calls.append((tr, va)) or gru.Net(cfg["hidden"]))
    recs = [Synthetic(10 * i, f"sub-{i // 2}") for i in range(20)]
    person = {data.n_stream_windows(r.n2_onset): r.subject for r in recs}
    train.fit(recs, {**CFG, "cuts": 1, "start_s": (0, 0)})
    held_out = []
    for tr, va in calls:
        trained, stopped = ({person[len(x)] for x, *_ in rows} for rows in (tr, va))
        assert len(tr) + len(va) == 20 and not trained & stopped
        held_out += stopped
        for *_, y, w, c in tr + va:
            left = 5 * (len(c) - 1 - torch.arange(len(c)))
            assert torch.equal(y, left.clamp(max=600).float()) and torch.equal(c, left // 30)
    assert len(held_out) == len(set(held_out)) == 10
