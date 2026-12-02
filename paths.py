#!/usr/bin/env python3
"""Where the models are cached on disk.

Every model this tool uses downloads from the Hugging Face hub (or the torch hub)
on first run and is read from disk after that. They all land under one folder,
`models/`, next to this file, so a clone that has run once keeps the weights and
skips the download next time.

Two cache roots cover the three download paths:

- `HF_CACHE` (models/hf) is passed as `cache_dir` to the audEERING model and its
  feature extractor, which come from the Hugging Face hub.
- `TORCH_HOME` (models/torch) is read by torch.hub and torchaudio, which host the
  Silero VAD and the SQUIM quality model. It is set as an environment variable
  here, before torch is imported, so torch writes to it.

Delete `models/` to force a fresh download.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

HF_CACHE = MODELS_DIR / "hf"
TORCH_HOME = MODELS_DIR / "torch"

# torch.hub and torchaudio read TORCH_HOME at call time, so setting it here (this
# module is imported before any model loads) sends their downloads into models/.
# `setdefault` lets an outer environment override it.
os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))

HF_CACHE.mkdir(parents=True, exist_ok=True)
TORCH_HOME.mkdir(parents=True, exist_ok=True)
