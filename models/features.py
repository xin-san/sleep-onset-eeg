"""284 features of one 5-s window: spectral power, amplitude and left-right correlation."""

from functools import lru_cache

import torch

from harness.data import SFREQ, WIN

SEG = int(SFREQ)
FINE = (((0.3, 1.0),) + tuple((float(f), float(f + 1)) for f in range(1, 20))
        + ((20.0, 24.0), (24.0, 30.0), (30.0, 37.0), (37.0, 45.0)))
COARSE = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 30.0), (30.0, 45.0))
N_FEATURES = 6 * len(FINE) + 4 * 3 + 2 + 6 * 3 * len(COARSE)


@lru_cache(maxsize=None)
def _band_matrix(bands, n):
    freqs = torch.fft.rfftfreq(n, 1.0 / SFREQ)
    rows = torch.stack([(freqs >= lo) & (freqs < hi) for lo, hi in bands]).to(torch.float32)
    return rows / rows.sum(1, keepdim=True)


def _log_band_power(x, bands):
    n = x.shape[-1]
    hann = torch.hann_window(n)
    power = torch.fft.rfft(x * hann).abs().square() / hann.square().sum()
    return torch.log(power @ _band_matrix(bands, n).T + 1e-3)


def _corr(a, b):
    return (a * b).sum(-1) / torch.sqrt((a * a).sum(-1) * (b * b).sum(-1) + 1e-6)


def window_features(X):
    """``X``: (n, 4, 640) uV, channels TP9, AF7, AF8, TP10 -> (n, 284)."""
    x = X.to(torch.float32)
    x = x - x.mean(-1, keepdim=True)
    tp9, af7, af8, tp10 = x.unbind(1)
    signals = torch.stack([tp9, af7, af8, tp10, af7 - af8, tp9 - tp10], dim=1)

    spectrum = _log_band_power(signals, FINE)
    amplitude = torch.log(torch.stack([x.std(-1), x.abs().amax(-1), x.diff(dim=-1).abs().mean(-1)], -1) + 1e-3)
    left_right = torch.stack([_corr(af7, af8), _corr(tp9, tp10)], dim=-1)

    # short events such as spindles show in the extremes over the window's five 1-s segments
    seconds = signals.unflatten(-1, (WIN // SEG, SEG))
    seconds = _log_band_power(seconds - seconds.mean(-1, keepdim=True), COARSE)
    events = torch.cat([seconds.amax(2), seconds.amin(2), seconds.std(2)], dim=-1)
    return torch.cat([spectrum.flatten(1), amplitude.flatten(1), left_right, events.flatten(1)], dim=1)
