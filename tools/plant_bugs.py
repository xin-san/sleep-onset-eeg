"""Plant one bug at a time in a copy of the repo and check that the tests notice.

Usage: python tools/plant_bugs.py [jobs]"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HARMLESS = ("a harmless edit", "harness/metric.py", "import functools\n", "import functools  # edited\n")
BUGS = [
    ("predictions matched to the wrong recordings", "harness/streaming.py",
     "np.array([r.rec for r in recordings])", "np.array(sorted(r.rec for r in recordings))"),
    ("scores matched to the wrong recordings", "harness/metric.py",
     "pd.Index(names, name", "pd.Index(pd.unique(np.asarray(rec).astype(str)), name"),
    ("seen and unseen pooled instead of averaged", "harness/metric.py",
     "float(np.mean(list(means.values())))", "float(table.wbmae.mean())"),
    ("NaN scores accepted", "harness/metric.py", "table.wbmae.isna().any() or ", ""),
    ("targets measured from the window start", "harness/data.py",
     "(np.asarray(start, dtype=np.float64) + WIN_S)", "np.asarray(start, dtype=np.float64)"),
    ("targets not capped at 600 s", "harness/data.py", "0.0, CAP_S)", "0.0, None)"),
    ("one window after sleep onset streamed", "harness/data.py",
     "int(np.floor(seconds / WIN_S + 1e-9))", "int(np.floor(seconds / WIN_S + 1e-9)) + 1"),
    ("stream shifted by one sample", "harness/data.py", "x[:, a:a + WIN]", "x[:, a + 1:a + 1 + WIN]"),
    ("signals left in volts", "harness/data.py", ".astype(np.float32) * np.float32(1e6)", ".astype(np.float32)"),
    ("incomplete dataset accepted", "harness/data.py", "if len(idx) != N_RECORDINGS:", "if False:"),
    ("stale signal cache accepted", "harness/data.py", "np.cumsum(n) - n)", "meta.offset.to_numpy())"),
    ("model can see the whole stream", "harness/streaming.py",
     "torch.tensor(X[j:j + 1])", "torch.from_numpy(X)[j:j + 1]"),
    ("start of the stream ignored", "harness/streaming.py", "stream_windows(self.start_s)", "stream_windows()"),
    ("every start scored from the beginning", "harness/evaluate.py", "fold.groups(), start_s)", "fold.groups())"),
    ("non-finite predictions accepted", "harness/streaming.py", "if not np.isfinite(y_pred).all():", "if False:"),
    ("validation recordings given to fit_fn", "harness/evaluate.py",
     "fit_fn(data.by_name(fold.train), fold.index)", "fit_fn(data.by_name(fold.train + fold.unseen), fold.index)"),
    ("every fold scored with the first model", "harness/evaluate.py",
     "        model = fit_fn(", "        model = model if fold.index else fit_fn("),
    ("score from a partial run", "harness/evaluate.py", "if folds != all_folds:", "if False:"),
    ("score from uncommitted code", "harness/evaluate.py", '*after["problems"]', ""),
    ("commit during a run unnoticed", "harness/evaluate.py", 'if after["commit"] != before["commit"]:', "if False:"),
    ("changes hidden from git status unnoticed", "harness/provenance.py",
     "return [f for f, blob in zip(files, now) if head.get(f) != blob]", "return []"),
    ("code from outside the repo accepted", "harness/provenance.py", "for f in sorted(loaded)]", "for f in ()]"),
    ("changed official code accepted", "harness/provenance.py", "for root in (REPO, OFFICIAL):", "for root in (REPO,):"),
    ("another version of the official repo accepted", "harness/official.py", "if head != COMMIT:", "if False:"),
    ("model state kept between recordings", "models/gru.py", "        self.h = [None] * len(self.nets)\n\n    @torch",
     "        self.h = getattr(self, \"h\", [None] * len(self.nets))\n\n    @torch"),
    ("running mean divided by the wrong count", "models/gru.py", "self.sum / (self.k + 1)", "self.sum / max(self.k, 1)"),
    ("decoding ignores the metric", "models/gru.py", ".repeat_interleave(BIN_S, -1) * w)", ".repeat_interleave(BIN_S, -1))"),
    ("output head left untrained", "models/train.py", " + 0.5 * (classes * real).sum() / real.sum()", ""),
    ("random starts drawn past sleep onset", "models/train.py",
     'np.minimum(cfg["start_s"], recording.n2_onset - WIN_S)', 'cfg["start_s"]'),
    ("classes made from the capped targets", "models/train.py", "torch.from_numpy(left)", "torch.from_numpy(y)"),
    ("early stopping split by recording, not person", "models/train.py", "part_of[r.subject] for r in train", "hash(r.rec) % cfg['nets'] for r in train"),
    ("early stopping on training participants", "models/train.py", "if p != j for row in rows]", "for row in rows]"),
]


def check(bug):
    name, file, old, new = bug
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(REPO, copy, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".venv"))
        text = (copy / file).read_text()
        if text.count(old) != 1:
            return f"cannot plant: found {text.count(old)} times"
        (copy / file).write_text(text.replace(old, new))
        run = subprocess.run([sys.executable, "-m", "pytest", "-qx", "-p", "no:cacheprovider", "tests"],
                             cwd=copy, capture_output=True, text=True)
    failed = [line for line in run.stdout.splitlines() if line.startswith("FAILED")]
    return f"caught by {failed[0].split(' - ')[0].split('::')[-1]}" if failed else f"MISSED (exit code {run.returncode})"


if __name__ == "__main__":
    if not any(Path(os.environ.get("DATASET_DIR", ".")).glob("sub-*")):
        sys.exit("needs the dataset in DATASET_DIR")
    if check(HARMLESS) != "MISSED (exit code 0)":
        sys.exit("the tests fail without a bug")
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        results = list(pool.map(check, BUGS))
    for (name, *_), result in zip(BUGS, results):
        print(f"{name:46s} {result}")
    caught = sum(result.startswith("caught") for result in results)
    print(f"{caught} of {len(BUGS)} planted bugs caught")
    sys.exit(caught != len(BUGS))
