"""Rallies from the sound of the ball.

When the picture is not good enough for ball tracking (a camera on the
ground, a far end too small to see), the sound still is: every racket hit and
every bounce is a short, sharp click well above the hall's background noise.
A rally is a run of such clicks less than a few seconds apart.

    events(wav)  -> times (s) and strength (dB above background) of the clicks
    rallies(...) -> runs of clicks: start, end, number of clicks

The clicks include bounces, so the number of shots is estimated as about half
the clicks. Hits near the camera are louder than hits at the far end.
"""
from __future__ import annotations

import numpy as np


def events(path, highpass_hz: float = 1500.0, min_db: float = 12.0, min_gap_s: float = 0.25):
    import scipy.io.wavfile as wavfile
    import scipy.signal as sg

    sr, x = wavfile.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32) / (32768.0 if x.dtype != np.float32 else 1.0)
    b, a = sg.butter(4, highpass_hz / (sr / 2), "high")
    y = sg.filtfilt(b, a, x)
    hop = int(0.005 * sr)
    n = len(y) // hop
    e = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-7
    level = 20 * np.log10(e)
    background = sg.medfilt(level, 201)                 # one second around each moment
    above = level - background
    peaks, props = sg.find_peaks(above, height=min_db, distance=int(min_gap_s / 0.005))
    return peaks * 0.005, props["peak_heights"]


def rallies(times, strength, max_gap_s: float = 2.5, min_clicks: int = 3):
    """Runs of clicks: list of dicts with start, end, clicks, loudest (dB)."""
    out, cur = [], []
    for t, s in zip(times, strength):
        if cur and t - cur[-1][0] >= max_gap_s:
            out.append(cur)
            cur = []
        cur.append((t, s))
    if cur:
        out.append(cur)
    res = []
    for run in out:
        if len(run) < min_clicks:
            continue
        ts = [t for t, _ in run]
        res.append({"start": float(ts[0]), "end": float(ts[-1]), "clicks": len(run),
                    "shots_est": max(1, int(round(len(run) / 2))),
                    "loudest_db": float(max(s for _, s in run))})
    return res
