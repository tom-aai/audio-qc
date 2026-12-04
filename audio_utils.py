#!/usr/bin/env python3
"""Load audio and chop it into utterances.

This holds two jobs:

1. Read any common audio file as 16 kHz mono float32, the format all three models
   want. soundfile reads the common containers; the rest (m4a, aac and a few more)
   are decoded with the ffmpeg CLI, so ffmpeg must be on PATH for those.

2. Split a file into utterances with the same logic as the voice-explorer
   preprocessing step (pipeline/00_preprocess_audio.py):
     a. Silero VAD finds the speech runs.
     b. `pad_and_merge` grows each run by a 100 ms buffer and merges runs that now
        touch, so nothing is clipped mid-word.
     c. `group_utterances` joins runs into one utterance until a gap of 500 ms or
        more (a clear end of speech) starts the next one.

   The preprocessing step does this to build one ~15 s clip, so it keeps only the
   first few utterances. This tool scores the whole file, so it keeps every
   utterance. It needs no network except the one-time model download.

Everything runs at 16 kHz. The preprocessing step works at the file's own rate to
keep the original samples for its output clip; here we only measure, so one rate
throughout is simpler and gives the same utterance boundaries.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

import paths  # noqa: F401  (sets TORCH_HOME before torch loads; keep this import)

# --- knobs (same values as the preprocessing step) --------------------------
TARGET_SR = 16_000        # every model wants 16 kHz mono
BUFFER_MS = 100           # silence kept around each speech run
END_SILENCE_MS = 500      # a gap this long or longer is a clear end of speech
VAD_THRESHOLD = 0.5
MIN_SPEECH_MS = 250       # a run shorter than this is dropped as a blip
MIN_SILENCE_MS = 100      # a gap shorter than this does not split a run

# The pipeline trims the leading silence, then reads this many seconds of audio
# from the first speech. Everything is measured on this one-minute clip: WADA and
# PESQ read it with the quiet kept (WADA needs the background between words), and
# the audEERING transformer reads its speech with the quiet removed. A minute is
# enough to characterize a voice and a recording, and the cap keeps a long file
# fast. When less than a minute is left after the first speech, that is used.
CLIP_SECONDS = 60.0

# --- accepted input formats --------------------------------------------------
# NATIVE_EXTS are the formats soundfile (libsndfile) reads directly. Everything
# else is decoded with the ffmpeg CLI, so ffmpeg must be on PATH for those.
# FFMPEG_EXTS lists the common ones so they show up in the README and in file
# discovery, but the loader is not limited to this list: any extension that is
# not native is handed to ffmpeg, so a container ffmpeg can read works even when
# it is not named here. Sample rate does not matter for either path; the loader
# resamples whatever comes back to 16 kHz.
NATIVE_EXTS = {".wav", ".wave", ".ogg", ".oga", ".flac", ".mp3", ".aiff",
               ".aif", ".aifc", ".au", ".snd", ".w64", ".rf64", ".caf"}
FFMPEG_EXTS = {".m4a", ".m4b", ".m4r", ".aac", ".mp4", ".m4v", ".mov", ".opus",
               ".weba", ".webm", ".wma", ".amr", ".3gp", ".3g2", ".mkv", ".mka",
               ".ac3", ".dts", ".ape", ".wv", ".ra", ".flv", ".avi", ".mpeg",
               ".mpg", ".ts", ".m2ts", ".mts", ".spx"}
AUDIO_EXTS = NATIVE_EXTS | FFMPEG_EXTS


# --- reading audio -----------------------------------------------------------
def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode a file soundfile cannot read, via the ffmpeg CLI. Returns (audio, sr)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"{path.name}: {path.suffix} files need ffmpeg to decode, but ffmpeg "
            "is not on PATH. Install it (for example `brew install ffmpeg`)."
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path),
             "-ac", "1", str(tmp_path)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{path.name}: ffmpeg could not decode it.\n{proc.stderr.strip()}"
            )
        audio, sr = sf.read(str(tmp_path), dtype="float32", always_2d=False)
    finally:
        tmp_path.unlink(missing_ok=True)
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample mono float32 audio. Uses torchaudio when present, else linear."""
    if sr_in == sr_out:
        return audio
    try:
        import torch
        import torchaudio.functional as AF

        t = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        out = AF.resample(t, sr_in, sr_out)
        return out.numpy().astype(np.float32)
    except Exception:
        n_out = int(round(len(audio) * sr_out / sr_in))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def load_wav_16k_mono(path: str | Path) -> np.ndarray:
    """Read any accepted audio file as 16 kHz mono float32 in [-1, 1].

    soundfile reads the native formats; everything else is decoded with ffmpeg,
    so a container ffmpeg understands works even when its extension is not in
    AUDIO_EXTS. Stereo is averaged to one channel. The source sample rate does not
    matter: a 44.1 kHz, 48 kHz or any other clip is resampled to 16 kHz here.
    """
    path = Path(path)
    if path.suffix.lower() in NATIVE_EXTS:
        try:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except sf.LibsndfileError:
            # Extension looked native but libsndfile could not read it (for
            # example an mp3 build without the codec); let ffmpeg try.
            audio, sr = _decode_with_ffmpeg(path)
    else:
        audio, sr = _decode_with_ffmpeg(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr != TARGET_SR:
        audio = _resample(audio, sr, TARGET_SR)
    return np.ascontiguousarray(audio, dtype=np.float32)


def save_wav_16k_mono(path: str | Path, samples: np.ndarray) -> None:
    """Write a 16 kHz mono clip to a 16-bit PCM WAV file.

    `samples` is float32 in [-1, 1] at TARGET_SR. The parent folder must already
    exist. PCM_16 keeps the file small and plays in any audio tool.
    """
    sf.write(
        str(path), np.asarray(samples, dtype=np.float32), TARGET_SR,
        subtype="PCM_16",
    )


# --- utterance chopping ------------------------------------------------------
def pad_and_merge(
    segments: list[tuple[int, int]], buffer: int, n_samples: int
) -> list[tuple[int, int]]:
    """Grow each (start, end) run by `buffer` samples on each side, clamp to
    [0, n_samples], then merge runs that now touch or overlap. Time order out.
    """
    if not segments:
        return []
    grown = sorted(
        (max(0, s - buffer), min(n_samples, e + buffer)) for s, e in segments
    )
    merged = [grown[0]]
    for s, e in grown[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def group_utterances(
    segments: list[tuple[int, int]], end_gap: int
) -> list[list[tuple[int, int]]]:
    """Group runs into complete utterances, splitting at a gap of `end_gap` or more.

    An utterance is a maximal stretch of runs separated by gaps shorter than
    `end_gap`. Runs must be in time order; utterances come back in time order, each
    a list of its runs.
    """
    if not segments:
        return []
    groups: list[list[tuple[int, int]]] = [[segments[0]]]
    for s, e in segments[1:]:
        prev_end = groups[-1][-1][1]
        if s - prev_end >= end_gap:
            groups.append([(s, e)])
        else:
            groups[-1].append((s, e))
    return groups


@lru_cache(maxsize=1)
def load_vad():
    """Load Silero VAD through torch.hub. Returns (get_speech_timestamps, model).

    The model downloads once to TORCH_HOME on first run and is read from disk after
    that. Cached, so one process loads it once.
    """
    import torch

    model, utils = torch.hub.load(
        "snakers4/silero-vad", "silero_vad", trust_repo=True
    )
    get_speech_timestamps = utils[0]
    return get_speech_timestamps, model


def speech_runs(audio: np.ndarray) -> list[tuple[int, int]]:
    """Speech runs as (start, end) sample indices at 16 kHz, from Silero VAD."""
    import torch

    get_speech_timestamps, model = load_vad()
    stamps = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=TARGET_SR,
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=MIN_SPEECH_MS,
        min_silence_duration_ms=MIN_SILENCE_MS,
    )
    return [(int(d["start"]), int(d["end"])) for d in stamps]


def speech_segments(audio: np.ndarray) -> list[tuple[int, int]]:
    """The VAD speech runs, grown by the 100 ms buffer and merged.

    Returns (start, end) sample pairs at 16 kHz. Everything outside these runs is
    the quiet that the speech-only steps remove. The VAD runs once here, and both
    `utterances_from_segments` and `speech_only` take the result, so a file is not
    run through the VAD twice.
    """
    runs = speech_runs(audio)
    buffer = int(BUFFER_MS / 1000 * TARGET_SR)
    return pad_and_merge(runs, buffer, len(audio))


def clip_from_first_speech(
    audio: np.ndarray, segments: list[tuple[int, int]]
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Trim the leading silence, then take one minute from the first speech.

    `segments` are the VAD speech runs for `audio` (from `speech_segments`). The
    leading silence before the first run is dropped, and the clip is the next
    CLIP_SECONDS of audio (less when the file ends sooner), with its own internal
    pauses kept. Returns (clip, clip_segments):

    - `clip` is that minute of audio, for the quality metrics (the quiet kept).
    - `clip_segments` are the speech runs inside the clip, shifted to the clip's own
      coordinates, for the transformer. The run crossing the one-minute edge is cut
      there; a cut shorter than 0.1 s is dropped so no run is too short for the model.

    When there is no speech at all, the clip is the first minute of the file and
    `clip_segments` is empty.
    """
    window = int(CLIP_SECONDS * TARGET_SR)
    if not segments:
        return audio[:window], []
    start = segments[0][0]
    end = min(start + window, len(audio))
    clip = audio[start:end]
    min_run = int(0.1 * TARGET_SR)
    clip_segments: list[tuple[int, int]] = []
    for s, e in segments:
        if s >= end:
            break
        cs = max(s, start) - start
        ce = min(e, end) - start
        if ce - cs >= min_run:
            clip_segments.append((cs, ce))
    return clip, clip_segments


def utterances_from_segments(
    audio: np.ndarray, segments: list[tuple[int, int]]
) -> list[np.ndarray]:
    """Group VAD segments into utterances and return each one's samples.

    Segments are grouped at a 500 ms gap (see this module's docstring). Each
    returned array is the concatenation of one utterance's speech runs, so the
    silence between runs is already gone. An empty list means no speech was found.
    """
    if not segments:
        return []
    end_gap = int(END_SILENCE_MS / 1000 * TARGET_SR)
    out = []
    for utt in group_utterances(segments, end_gap):
        out.append(np.concatenate([audio[s:e] for s, e in utt]))
    return out


def speech_only(audio: np.ndarray, segments: list[tuple[int, int]]) -> np.ndarray:
    """Concatenate the VAD segments into one signal, with the quiet removed.

    This is the whole-file signal fed to the transformer: every speech run joined
    in time order, with the silence between runs dropped. Most input is one speaker
    on one channel, so the removed quiet is just that speaker's pauses, and dropping
    it keeps the model from pooling emotion over silence. Returns an empty array
    when no speech was found.
    """
    if not segments:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([audio[s:e] for s, e in segments])


def utterance_audios(audio: np.ndarray) -> list[np.ndarray]:
    """VAD-chop a 16 kHz mono clip into utterances in one call (convenience)."""
    return utterances_from_segments(audio, speech_segments(audio))
