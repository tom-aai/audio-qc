#!/usr/bin/env python3
"""Audio QC: run the audEERING AVD, WADA-SNR and PESQ quality stats on a folder.

Point AUDIO_DIR below at a folder of audio files, run this file, and it writes one
JSON with a block of statistics per file. It also saves the speech-only audio for
each file: the detected speech joined together, with the quiet between words
removed. The WAVs go under SPEECH_OUTPUT_DIR, one per input. See the README for the
full pipeline and the output shape.

    uv run main.py

On the first run it downloads three models from the Hugging Face and torch hubs
into models/ (about 0.7 GB in total). Later runs read them from disk and skip the
download.

Silero VAD first trims the leading silence, then the pipeline reads ONE MINUTE of
audio from the first speech (CLIP_SECONDS), or less when the file ends sooner. Both
paths start from that same minute; they differ only on whether the quiet stays in.

WHAT IT MEASURES, PER FILE
--------------------------
- audEERING AVD (arousal, valence, dominance):
    Inside the minute, Silero VAD drops the quiet (most input is one speaker on one
    channel, so the quiet is just that speaker's pauses). The speech is chopped into
    utterances (group runs at a 500 ms gap, same logic as the voice-explorer
    preprocessing step). Each utterance is scored on its own, and the per-utterance
    min / mean / max / sd of arousal, valence and dominance is reported. The same
    speech, joined into one signal, is scored for a single combined arousal, valence
    and dominance.
- WADA-SNR: one no-reference signal-to-noise value (dB). It reads the same minute
    with the quiet kept, because it measures the background noise between words.
- Quality (PESQ): one perceptual quality value (about 1.0..4.5), from the same
    minute with the quiet kept.
"""
from __future__ import annotations

# =============================================================================
# CONFIG - edit these.
# =============================================================================

# The folder of audio files to score. Drop your files into data/audio_in/, or
# point this at another folder. It may be an absolute path ("/Users/me/clips") or
# a path relative to this file.
AUDIO_DIR = "data/audio_in"

# Where to write the results. Relative paths are relative to this file.
OUTPUT_JSON = "data/output/audio_qc_results.json"

# Where to save the speech-only audio: one WAV per input file, holding the detected
# speech joined together with the quiet between words removed (the same signal the
# audEERING model scores). Files mirror the input's name under this folder, so a
# nested input keeps its own path. Set to None to skip saving audio.
SPEECH_OUTPUT_DIR = "data/output/speech"

# Search AUDIO_DIR's subfolders too, or only its top level.
RECURSIVE = True

# =============================================================================
# End of config.
# =============================================================================

import json
import sys
import time
from pathlib import Path

import numpy as np

import audio_utils
import avd
import quality
import wada

HERE = Path(__file__).resolve().parent


def preload_models() -> None:
    """Load the three models and the WADA curve once, before the file loop.

    All of this is cached, so it would happen on the first file anyway. Doing it
    here, with a line per model, front-loads the one-time cost and keeps it out of
    the per-file progress below, so the loop is pure scoring.
    """
    print("Loading models once (the first run also downloads them, ~0.7 GB)...",
          flush=True)
    t0 = time.perf_counter()
    audio_utils.load_vad()
    print("  Silero VAD ready", flush=True)
    avd.load_model()
    print("  audEERING AVD ready", flush=True)
    quality.load_model()
    print("  SQUIM quality ready", flush=True)
    wada.warm_up()
    print("  WADA-SNR ready", flush=True)
    print(f"Models ready in {time.perf_counter() - t0:.1f}s.\n", flush=True)


def _resolve(p: str) -> Path:
    """A config path: absolute as given, else relative to this file."""
    path = Path(p)
    return path if path.is_absolute() else HERE / path


def find_audio_files(root: Path) -> list[Path]:
    """Every accepted audio file under `root`, sorted. Honors RECURSIVE."""
    walk = root.rglob("*") if RECURSIVE else root.glob("*")
    files = [
        p for p in walk
        if p.is_file() and p.suffix.lower() in audio_utils.AUDIO_EXTS
    ]
    return sorted(files)


def _axis_stats(values: list[float]) -> dict[str, float | None]:
    """min / mean / max / sd of one list of numbers.

    `sd` is the sample standard deviation (ddof=1). It needs at least two values,
    so it is None when there is only one utterance, and every field is None when
    there are no utterances.
    """
    if not values:
        return {"min": None, "mean": None, "max": None, "sd": None}
    arr = np.asarray(values, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else None
    return {
        "min": round(float(arr.min()), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
        "sd": round(sd, 4) if sd is not None else None,
    }


def analyze_file(path: Path, speech_out: Path | None = None) -> dict:
    """Run every stat on one file and return its result block.

    When `speech_out` is given and the file has speech, the speech-only signal (the
    detected speech joined together, with the quiet between words removed) is written
    there as a WAV, and its path goes in the result under `speech_wav`.
    """
    audio = audio_utils.load_wav_16k_mono(path)

    # VAD once on the whole file, then trim the leading silence and take one minute
    # from the first speech. The whole pipeline reads this clip. Both paths start
    # from it; `clip_segments` are its speech runs (in the clip's coordinates).
    segments = audio_utils.speech_segments(audio)
    clip, clip_segments = audio_utils.clip_from_first_speech(audio, segments)
    clip_start = (segments[0][0] / audio_utils.TARGET_SR) if segments else 0.0

    # Transformer path: the clip's speech, with the quiet dropped. `utterances`
    # groups the runs, and `speech` joins them into one signal for the combined pass.
    utterances = audio_utils.utterances_from_segments(clip, clip_segments)
    speech = audio_utils.speech_only(clip, clip_segments)

    # Save that speech-only signal when asked. An empty signal (no speech found)
    # writes nothing, and `speech_wav` stays None.
    speech_wav = None
    if speech_out is not None and speech.size:
        speech_out.parent.mkdir(parents=True, exist_ok=True)
        audio_utils.save_wav_16k_mono(speech_out, speech)
        try:
            speech_wav = str(speech_out.relative_to(HERE))
        except ValueError:
            speech_wav = str(speech_out)

    per_utt = [avd.score(u) for u in utterances]
    per_utterance_stats = {
        axis: _axis_stats([u[axis] for u in per_utt])
        for axis in ("arousal", "valence", "dominance")
    }
    whole_file_avd = avd.score(speech) if speech.size else {
        "arousal": None, "valence": None, "dominance": None
    }

    # Quality path: the same clip, with the quiet kept. WADA reads the
    # background-noise floor between words, so it needs the silence.
    return {
        "duration_sec": round(len(audio) / audio_utils.TARGET_SR, 2),
        "clip_start_sec": round(clip_start, 2),
        "clip_sec": round(len(clip) / audio_utils.TARGET_SR, 2),
        "speech_sec": round(len(speech) / audio_utils.TARGET_SR, 2),
        "audeering": {
            "num_utterances": len(utterances),
            "per_utterance": per_utterance_stats,
            "whole_file": whole_file_avd,
        },
        "wada_snr_db": wada.wada_snr_db(clip),
        "audio_quality_pesq": quality.quality_pesq(clip),
        "speech_wav": speech_wav,
    }


def main() -> None:
    audio_dir = _resolve(AUDIO_DIR)
    out_path = _resolve(OUTPUT_JSON)
    speech_dir = _resolve(SPEECH_OUTPUT_DIR) if SPEECH_OUTPUT_DIR else None

    if not audio_dir.exists():
        audio_dir.mkdir(parents=True, exist_ok=True)
        print(f"Made {audio_dir}.")
        print("Put your audio files there and run this again, or point AUDIO_DIR "
              "at a folder you already have.")
        return

    files = find_audio_files(audio_dir)
    if not files:
        exts = ", ".join(sorted(e.lstrip(".") for e in audio_utils.AUDIO_EXTS))
        print(f"No audio files found in {audio_dir}.")
        print(f"Accepted formats: {exts}.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Scoring {len(files)} file(s) from {audio_dir}.\n")

    preload_models()

    run_start = time.perf_counter()
    results: dict[str, dict] = {}
    for i, path in enumerate(files, 1):
        # A name relative to the audio folder, so nested files stay distinct.
        name = str(path.relative_to(audio_dir))
        print(f"  [{i}/{len(files)}] {name}", flush=True)
        t0 = time.perf_counter()
        try:
            # Mirror the input's name under the speech folder, as a .wav.
            speech_out = (speech_dir / name).with_suffix(".wav") if speech_dir else None
            res = analyze_file(path, speech_out=speech_out)
            results[name] = res
            avd_block = res["audeering"]
            print(f"        {avd_block['num_utterances']} utterance(s), "
                  f"snr {res['wada_snr_db']} dB, pesq {res['audio_quality_pesq']} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad file should not stop the run
            results[name] = {"error": str(exc)}
            print(f"        failed: {exc}", flush=True)
        # Write after each file, so a long run is never lost.
        out_path.write_text(json.dumps(results, indent=2))

    ok = sum(1 for r in results.values() if "error" not in r)
    elapsed = time.perf_counter() - run_start
    print(f"\nDone. Scored {ok}/{len(files)} file(s) in {elapsed:.1f}s.")
    print(f"Wrote {out_path}.")
    if speech_dir is not None:
        saved = sum(1 for r in results.values() if r.get("speech_wav"))
        print(f"Saved {saved} speech-only WAV(s) to {speech_dir}.")


if __name__ == "__main__":
    sys.exit(main())
