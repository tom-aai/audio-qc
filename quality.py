#!/usr/bin/env python3
"""Audio quality as a perceptual PESQ score (higher is better).

This uses TorchAudio's SQUIM objective model, which predicts PESQ (Perceptual
Evaluation of Speech Quality) from a single clip, with no clean reference. PESQ
runs about 1.0 (poor) to 4.5 (excellent). It was trained to track how people rate
speech, so it reacts to what the ear hears: band-limiting and muffling, coloration
from a cheap mic, room reverberation and background noise. A high number means the
clip sounds clean and close-miked; a low number means a poor mic, a distant or
reverberant room, or audible noise.

It is computed once over the whole input file, not per utterance. The model
downloads its weights once to the models/ folder on first use and reads them from
disk after that. It runs on CPU at about half a second per clip.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import paths  # noqa: F401  (sets TORCH_HOME before torch loads; keep this import)

TARGET_SR = 16_000
# PESQ runs about 1.0..4.5; clamp to that range so one odd clip cannot stretch a
# downstream color scale. A clip that cannot be scored returns None instead.
_Q_MIN = 1.0
_Q_MAX = 4.5

# The longest clip sent to the model in one pass, in seconds. The SQUIM model
# cannot take a multi-minute clip in one go (it exhausts memory), so a longer clip
# is scored in windows of this length and the per-window scores are averaged with
# a weight per window length. A clip at or under this is one pass, unchanged.
MAX_SECONDS = 30.0


@lru_cache(maxsize=1)
def _load_model():
    """Load the SQUIM objective model once. Returns an eval-mode torch module."""
    import torch  # noqa: F401  (ensures torch is present for the model)
    from torchaudio.pipelines import SQUIM_OBJECTIVE

    model = SQUIM_OBJECTIVE.get_model()
    model.eval()
    return model


def load_model():
    """Load the SQUIM model now (cached). Call once up front to front-load the cost."""
    return _load_model()


def _pesq_once(x: np.ndarray) -> float:
    """One SQUIM forward pass on a 16 kHz clip. Returns the raw PESQ (not clamped)."""
    import torch

    model = _load_model()
    with torch.no_grad():
        _stoi, pesq, _sisdr = model(torch.from_numpy(x).unsqueeze(0))
    return float(pesq)


def quality_pesq(samples: np.ndarray, sr: int = TARGET_SR) -> float | None:
    """Predicted PESQ for one mono clip, or None when it cannot be scored.

    `samples` is float32 in [-1, 1] at `sr`. The model wants 16 kHz. Returns None
    for an empty or too-short clip (under a quarter second).

    A clip at or under MAX_SECONDS is scored in one pass. A longer clip is split
    into windows of MAX_SECONDS, each is scored, and the values are averaged with a
    weight per window length. SQUIM cannot take a multi-minute clip in one pass, so
    this keeps a long file from exhausting memory.
    """
    _MIN = TARGET_SR // 4  # SQUIM needs about a quarter second of speech to judge

    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return None
    if sr != TARGET_SR:
        from audio_utils import _resample

        x = _resample(x, sr, TARGET_SR)
    if x.size < _MIN:
        return None

    try:
        win = int(MAX_SECONDS * TARGET_SR)
        if x.size <= win:
            value = _pesq_once(x)
        else:
            # A short final tail is merged into the window before it, so no window
            # is below the model's minimum length.
            chunks = [x[s:s + win] for s in range(0, x.size, win)]
            if len(chunks) >= 2 and chunks[-1].size < _MIN:
                chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
                chunks.pop()
            total = 0.0
            weight = 0
            for chunk in chunks:
                total += _pesq_once(chunk) * chunk.size
                weight += chunk.size
            value = total / weight
    except Exception as exc:  # noqa: BLE001 - a bad clip should not stop the run
        print(f"WARNING: could not score a clip for quality: {exc}")
        return None

    if value != value:  # NaN guard
        return None
    value = min(max(value, _Q_MIN), _Q_MAX)
    return round(value, 2)
