"""Training of the ensemble. Every net is early-stopped on participants it was not trained on. The feature
scaling is shared and computed on all training recordings."""

import copy

import numpy as np
import torch
from torch import nn

from harness.data import WIN_S
from models.features import window_features
from models.gru import Net, StreamGRU, decode, onset_class, sequence_inputs, standardise
from models.metric_weights import EDGES, window_weights

SWAP_LEFT_RIGHT = [3, 2, 1, 0]


def _batch(rows):
    return [nn.utils.rnn.pad_sequence(column, batch_first=True) for column in zip(*rows)]


def _loss(net, x, y, w, c):
    logits, _, seconds, near = net(x)
    real = (w > 0).float()        # 0 where a stream is padded
    metric = (w * (seconds - y).abs()).sum() / len(y)
    close = nn.functional.binary_cross_entropy_with_logits(
        near, (y[..., None] < torch.tensor(EDGES)).float(), reduction="none").mean(-1)
    classes = nn.functional.cross_entropy(logits.flatten(0, 1), c.flatten(), reduction="none").view_as(w)
    return metric / 60.0 + 0.5 * (close * real).sum() / real.sum() + 0.5 * (classes * real).sum() / real.sum()


def _train_one(tr, va, cfg, seed):
    torch.manual_seed(seed)
    net = Net(cfg["hidden"], cfg["input_dropout"], cfg["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    x_val, _, y_val, w_val, _ = _batch(va)
    k = torch.arange(x_val.shape[1])
    best, best_error = None, float("inf")
    for epoch in range(cfg["epochs"]):
        net.train()
        for b in torch.randperm(len(tr)).split(cfg["batch"]):
            x, x_swapped, y, w, c = _batch([tr[i] for i in b])
            swap = torch.rand(len(b)) < 0.5
            loss = _loss(net, torch.where(swap[:, None, None], x_swapped, x), y, w, c)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            p = torch.stack([decode(q, k) for q in torch.softmax(net(x_val)[0], dim=-1)])
        error = float((w_val * (p - y_val).abs()).sum() / len(p))
        if epoch >= cfg["min_epochs"] and error < best_error:
            best, best_error = copy.deepcopy(net.state_dict()), error
    net.load_state_dict(best)
    return net


def fit(train, cfg):
    """Every recording is cut ``cuts`` times at random starts, because the sealed streams do not start
    where the recordings do."""
    rng = np.random.default_rng(cfg["seed"])
    whole = torch.cat([window_features(torch.from_numpy(r.stream_windows()[0])) for r in train])
    mu, sd = whole.mean(0), whole.std(0).clamp_min(1e-6)

    def example(recording, start_s):
        X, y, start = recording.stream_windows(start_s)
        x, x_swapped = (sequence_inputs(standardise(window_features(torch.from_numpy(v)), mu, sd))
                        for v in (X, X[:, SWAP_LEFT_RIGHT]))
        left = recording.n2_onset - (start + WIN_S)
        return (x, x_swapped, torch.from_numpy(y).float(), torch.from_numpy(window_weights(y)).float(),
                onset_class(torch.from_numpy(left)))

    def random_starts(recording):
        low, high = np.minimum(cfg["start_s"], recording.n2_onset - WIN_S)
        return rng.uniform(low, high, cfg["cuts"])

    examples = [[example(r, s) for s in random_starts(r)] for r in train]
    subjects = sorted({r.subject for r in train})
    part_of = dict(zip(rng.permutation(subjects), np.arange(len(subjects)) % cfg["nets"]))
    part = [part_of[r.subject] for r in train]
    nets = []
    for j in range(cfg["nets"]):
        tr = [row for rows, p in zip(examples, part) if p != j for row in rows]
        va = [rows[0] for rows, p in zip(examples, part) if p == j]
        nets.append(_train_one(tr, va, cfg, cfg["seed"] * 1000 + j))
    return StreamGRU(mu, sd, nets)
