#!/usr/bin/env python3
"""The audEERING arousal / valence / dominance model.

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim. It is a
wav2vec2-large-robust pruned to 12 layers and fine-tuned on MSP-Podcast for
dimensional emotion. One forward pass returns a pooled embedding (which this tool
ignores) and three regression scores in about [0, 1]: arousal, dominance and
valence.

`score` takes one clip and returns a dict with the three values. `main.py` calls
it once per utterance and once on the whole file.

The model ships a custom two-output head, so the head class is defined here, the
same shape as the model card. It runs on CPU: a few short clips score fast enough,
and MPS can trip on some wav2vec2 ops. Weights download once (~1.2 GB) to the
models/ folder and are read from disk after that.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import paths

MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

# The model's native output column order. Do not reorder it; `score` names the
# columns from this list.
AVD_SCORE_ORDER = ["arousal", "dominance", "valence"]

# The longest clip sent to the model in one forward pass, in seconds. The model
# is a transformer, so its memory and time grow with the square of the clip
# length. A clip longer than this is scored in windows of this length, and the
# per-window scores are averaged with a weight per window length. That keeps a
# long file (several minutes) from exhausting memory, and for a short clip (at or
# under the window) it is still one pass, so nothing changes there.
MAX_SECONDS = 30.0


@lru_cache(maxsize=1)
def load_model():
    """Load the audEERING model and its feature extractor. Cached per process."""
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2FeatureExtractor
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class RegressionHead(nn.Module):
        """The fine-tuned head: a tanh dense layer, then a linear output."""

        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, features):
            x = self.dropout(features)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            return self.out_proj(x)

    class EmotionModel(Wav2Vec2PreTrainedModel):
        """wav2vec2 backbone, mean-pooled, then the regression head.

        forward returns (pooled_hidden_states, logits): the embedding and the three
        scores.
        """

        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            if hasattr(self, "post_init"):
                self.post_init()
            else:  # pragma: no cover - old transformers
                self.init_weights()

        def forward(self, input_values):
            outputs = self.wav2vec2(input_values)
            hidden_states = outputs[0]
            hidden_states = torch.mean(hidden_states, dim=1)
            logits = self.classifier(hidden_states)
            return hidden_states, logits

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        MODEL_ID, cache_dir=str(paths.HF_CACHE)
    )
    model = EmotionModel.from_pretrained(MODEL_ID, cache_dir=str(paths.HF_CACHE))
    model.eval()
    return model, extractor


def _score_once(samples: np.ndarray, sr: int) -> dict[str, float]:
    """One forward pass. Returns the three raw scores by name (not rounded)."""
    import torch

    model, extractor = load_model()
    feats = extractor(samples, sampling_rate=sr, return_tensors="pt").input_values
    with torch.no_grad():
        _hidden, logits = model(feats)
    row = logits.squeeze(0).cpu().numpy().astype(np.float32)
    return {name: float(row[i]) for i, name in enumerate(AVD_SCORE_ORDER)}


def score(samples: np.ndarray, sr: int = 16_000) -> dict[str, float]:
    """Arousal, valence and dominance for one mono clip.

    `samples` is float32 in [-1, 1]. Returns {"arousal", "valence", "dominance"},
    each rounded to four places. The columns are read in the model's native order
    (AVD_SCORE_ORDER) and returned by name, so the caller never depends on order.

    A clip at or under MAX_SECONDS is scored in one pass. A longer clip is split
    into windows of MAX_SECONDS, each window is scored, and the three values are
    averaged across windows with a weight per window length (so a short final
    window counts less). That keeps a multi-minute file from exhausting memory.
    """
    x = np.asarray(samples, dtype=np.float32)
    win = int(MAX_SECONDS * sr)
    if x.size <= win:
        by_name = _score_once(x, sr)
    else:
        # Cut into windows. A short final tail is merged into the window before it,
        # so no window is too short for the model's convolutional front end.
        chunks = [x[s:s + win] for s in range(0, x.size, win)]
        min_tail = int(0.5 * sr)
        if len(chunks) >= 2 and chunks[-1].size < min_tail:
            chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
            chunks.pop()
        totals = {name: 0.0 for name in AVD_SCORE_ORDER}
        weight = 0
        for chunk in chunks:
            part = _score_once(chunk, sr)
            for name in AVD_SCORE_ORDER:
                totals[name] += part[name] * chunk.size
            weight += chunk.size
        by_name = {name: totals[name] / weight for name in AVD_SCORE_ORDER}
    return {
        "arousal": round(by_name["arousal"], 4),
        "valence": round(by_name["valence"], 4),
        "dominance": round(by_name["dominance"], 4),
    }
