"""The public Muse recordings (NEMAR nm000287) and the streams cut from them."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
import pandas as pd

CHANNELS = ("TP9", "AF7", "AF8", "TP10")
SFREQ = 128.0
WIN_S = 5.0
WIN = int(WIN_S * SFREQ)
CAP_S = 600.0
N_RECORDINGS = 540


def dataset_dir():
    return Path(os.environ["DATASET_DIR"])


def output_dir():
    path = Path(os.environ["OUTPUT_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def _index():
    tables = []
    for f in sorted(dataset_dir().glob("sub-*/sub-*_sessions.tsv")):
        t = pd.read_csv(f, sep="\t")
        t.insert(0, "subject", f.name.split("_")[0])
        tables.append(t)
    idx = pd.concat(tables, ignore_index=True).rename(columns={"session_id": "session"})
    if len(idx) != N_RECORDINGS:
        raise RuntimeError(f"{dataset_dir()} has {len(idx)} recordings, expected {N_RECORDINGS}")
    idx.insert(0, "rec", idx.subject + "_" + idx.session)
    return idx.sort_values("rec").reset_index(drop=True)


def load_index():
    """One row per recording. ``n2_onset``, ``recording_duration`` and ``sample_count`` leak the label."""
    return _index().copy()


def _read_raw(subject, session):
    folder, stem = dataset_dir() / subject / session / "eeg", f"{subject}_{session}_task-sleeponset"
    raw = mne.io.read_raw_brainvision(folder / f"{stem}_eeg.vhdr", preload=True, verbose="error")
    # float32 before the scaling to uV: bit-identical to the organisers' windows
    return raw.get_data(picks=list(CHANNELS)).astype(np.float32) * np.float32(1e6)


def _build_cache(signals, meta):
    chunks, rows, offset = [], [], 0
    for r in _index().itertuples():
        x = _read_raw(r.subject, r.session)
        chunks.append(x)
        rows.append({"rec": r.rec, "offset": offset, "n_samples": x.shape[1]})
        offset += x.shape[1]
    np.save(signals, np.concatenate(chunks, axis=1))
    pd.DataFrame(rows).to_csv(meta, index=False)


@lru_cache(maxsize=1)
def _signals():
    signals, meta = output_dir() / "signals.npy", output_dir() / "signals.csv"
    if not (signals.exists() and meta.exists()):
        _build_cache(signals, meta)
    sig, table = np.load(signals, mmap_mode="r"), pd.read_csv(meta).set_index("rec")
    _check_cache(sig.shape, table, _index())
    return sig, table


def _check_cache(shape, meta, idx):
    n = meta.n_samples.to_numpy()
    if (list(meta.index) != list(idx.rec) or not np.array_equal(n, idx.sample_count.to_numpy())
            or not np.array_equal(meta.offset.to_numpy(), np.cumsum(n) - n)
            or tuple(shape) != (len(CHANNELS), int(n.sum()))):
        raise RuntimeError(f"the signal cache in {output_dir()} does not match the dataset; delete signals.*")


@dataclass(frozen=True)
class Recording:
    rec: str
    subject: str
    split: str
    n2_onset: float

    def signal(self):
        """The whole recording (4, n) in uV, including the 300 s after sleep onset."""
        sig, meta = _signals()
        m = meta.loc[self.rec]
        return np.asarray(sig[:, m.offset:m.offset + m.n_samples])

    def stream_windows(self, start_s=0.0):
        """The stream that starts ``start_s`` into the recording, or earlier if that leaves no
        window before sleep onset: windows (n, 4, 640), targets, window starts."""
        if not start_s >= 0.0:
            raise ValueError(f"{self.rec}: stream start {start_s}")
        start_s = min(start_s, self.n2_onset - WIN_S)
        start = start_s + np.arange(n_stream_windows(self.n2_onset - start_s)) * WIN_S
        x = self.signal()
        X = np.zeros((len(start), len(CHANNELS), WIN), dtype=np.float32)
        for j, a in enumerate(np.round(start * SFREQ).astype(np.int64)):
            X[j] = x[:, a:a + WIN]
        return X, window_targets(self.n2_onset, start), start


def n_stream_windows(seconds):
    return int(np.floor(seconds / WIN_S + 1e-9))


def window_targets(n2_onset, start):
    """Seconds from the end of each window to sleep onset, capped at 600."""
    return np.clip(n2_onset - (np.asarray(start, dtype=np.float64) + WIN_S), 0.0, CAP_S)


def recordings(split=None):
    idx = _index()
    if split is not None:
        idx = idx[idx.split == split]
    return [Recording(r.rec, r.subject, r.split, float(r.n2_onset)) for r in idx.itertuples()]


def by_name(names):
    table = {r.rec: r for r in recordings()}
    return [table[n] for n in names]
