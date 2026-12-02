#!/usr/bin/env python3
"""WADA-SNR: a no-reference signal-to-noise ratio, in decibels.

This reports how much background noise a clip has, with no clean reference. A high
number is a quiet background; a low number is audible hiss, hum or room noise. It
is computed once over the whole input file, not per utterance.

HOW IT WORKS
------------
Clean speech has a very peaky amplitude histogram (its magnitude is close to a
Gamma distribution with shape 0.4). Gaussian background noise is far flatter. As
noise is added, the histogram flattens in a way that maps to one number. WADA
(Waveform Amplitude Distribution Analysis, Kim & Stern, Interspeech 2008) measures
that flattening with

    v3 = log(mean(|z|)) - mean(log(|z|))

the log-ratio of the arithmetic to the geometric mean of the sample magnitudes.
The value is scale-free (loudness does not change it) and rises from pure noise
(about 0.41) to pure Gamma-0.4 speech (about 1.63). A calibration curve, built
here from the model, maps v3 to an SNR in dB.

LIMITS
------
WADA assumes speech plus roughly stationary additive noise. It saturates at 100 dB
on very clean clips, so it cannot rank clean clips against each other; its useful
end is the low end, where it flags noisy ones. Read it as "how much background
noise", and read the PESQ quality score for overall listening quality.

This is self-contained: no network, no model download. It only needs numpy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

_EPS = 1e-10
_SPEECH_SHAPE = 0.4        # |clean speech| ~ Gamma(shape 0.4)
_SNR_MIN_DB = -20.0        # the curve runs over this range; WADA clamps to its ends
_SNR_MAX_DB = 100.0        # 100 dB means "no noise found"
_TABLE_N = 10_000_000      # samples used to build the calibration curve
_TABLE_SEED = 0            # fixed, so the curve (and the scores) are reproducible


@lru_cache(maxsize=1)
def _wada_table() -> tuple[np.ndarray, np.ndarray]:
    """The (db, g) calibration curve: v3 expected at each integer dB SNR."""
    rng = np.random.default_rng(_TABLE_SEED)
    mag = rng.gamma(_SPEECH_SHAPE, 1.0, size=_TABLE_N)
    sign = rng.choice((-1.0, 1.0), size=_TABLE_N)
    speech = mag * sign
    noise = rng.standard_normal(_TABLE_N)
    p_speech = float(np.mean(speech * speech))
    p_noise = float(np.mean(noise * noise))

    db = np.arange(int(_SNR_MIN_DB), int(_SNR_MAX_DB) + 1).astype(np.float64)
    g = np.empty(db.size, dtype=np.float64)
    for i, snr in enumerate(db):
        alpha = np.sqrt(p_speech / (p_noise * 10.0 ** (snr / 10.0)))
        g[i] = _v3(speech + alpha * noise)
    return db, g


def warm_up() -> None:
    """Build the calibration curve now (cached), so the first score is not slow.

    The curve is built from 10M samples, which takes a few seconds. Calling this
    up front moves that one-time cost out of the first file's timing.
    """
    _wada_table()


def _v3(wav: np.ndarray) -> float:
    """log(arithmetic mean) - mean(log) of the peak-normalized magnitudes."""
    z = np.abs(np.asarray(wav, dtype=np.float64))
    peak = float(z.max()) if z.size else 0.0
    if peak <= _EPS:
        return float("nan")
    z = np.maximum(z / peak, _EPS)
    v1 = max(_EPS, float(z.mean()))
    return float(np.log(v1) - np.mean(np.log(z)))


def wada_snr_db(samples: np.ndarray) -> float | None:
    """WADA-SNR of a mono clip, in decibels. None when it cannot be found.

    `samples` is float32 in [-1, 1]. Returns None for an empty or near-silent clip.
    The value is clamped to [-20, 100] dB, the range of the curve.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.size < 2:
        return None
    v3 = _v3(x)
    if v3 != v3:  # NaN: the clip is silent
        return None

    db, g = _wada_table()
    # The curve is almost but not strictly monotonic, so take the last point below
    # v3, then interpolate to the next (the reference implementation does the same).
    below = np.nonzero(g < v3)[0]
    if below.size == 0:
        snr = _SNR_MIN_DB
    else:
        j = int(below[-1])
        if j >= g.size - 1:
            snr = _SNR_MAX_DB
        else:
            frac = (v3 - g[j]) / (g[j + 1] - g[j])
            snr = float(db[j] + frac * (db[j + 1] - db[j]))

    snr = float(np.clip(snr, _SNR_MIN_DB, _SNR_MAX_DB))
    return round(snr, 2)
