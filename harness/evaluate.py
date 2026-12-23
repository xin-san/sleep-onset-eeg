"""Cross-validation that scores a model the way the sealed test does and saves every prediction."""

import json
from datetime import datetime

import pandas as pd

from harness import data, provenance, split
from harness.metric import recording_scores, summarize
from harness.streaming import predict


def run_dir(name):
    path = data.output_dir() / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    path.mkdir(parents=True)
    return path


def evaluate(model, groups, start_s=0.0):
    """Stream the recordings in ``groups`` (name -> 'seen' or 'unseen'); return the predictions and
    one score per recording."""
    preds = predict(model, data.by_name(groups), start_s)
    scores = recording_scores(preds.y_true, preds.y_pred, preds.rec).to_frame()
    return preds, scores.assign(group=pd.Series(groups))


def run_cv(fit_fn, name, config, starts=(0, 180), folds=None):
    """Train with ``fit_fn(train_recordings, fold_index)`` on every fold and stream the held-out recordings
    from ``starts`` seconds in.

    The result is under ``summary["scores"]`` only if all folds ran and all the code they used was
    committed. Otherwise it is under ``summary["unverified"]``, with the reasons in ``summary["problems"]``."""
    all_folds = split.make_folds()
    folds = all_folds if folds is None else [all_folds[k] for k in folds]
    out = run_dir(name)
    before = provenance.code_state()
    tables = {str(start_s): [] for start_s in starts}
    for fold in folds:
        model = fit_fn(data.by_name(fold.train), fold.index)
        for start_s in starts:
            preds, scores = evaluate(model, fold.groups(), start_s)
            preds.to_csv(out / f"predictions-start{start_s}-fold{fold.index}.csv.gz", index=False)
            scores.to_csv(out / f"scores-start{start_s}-fold{fold.index}.csv")
            tables[str(start_s)].append(scores)
            print(f"{name}, fold {fold.index}, from {start_s} s: {summarize(scores)}", flush=True)

    after = provenance.code_state()
    problems = sorted({*before["problems"], *after["problems"]})
    if after["commit"] != before["commit"]:
        problems.append(f"commit changed during the run: {before['commit'][:7]} -> {after['commit'][:7]}")
    if folds != all_folds:
        problems.append(f"only folds {[f.index for f in folds]} ran")
    pooled = {start_s: summarize(pd.concat(t)) for start_s, t in tables.items()}
    summary = {"name": name, "config": config, "commit": before["commit"], "problems": problems,
               "unverified" if problems else "scores": pooled}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    return summary
