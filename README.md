# audio-qc

Run three audio-quality stats on a folder of audio files and get one JSON back:

- **audEERING AVD** — arousal, valence and dominance, per utterance and for the whole file.
- **WADA-SNR** — a no-reference signal-to-noise ratio in decibels, for the whole file.
- **Audio quality (PESQ)** — a perceptual quality score (about 1.0 to 4.5), for the whole file.

No API key is needed. The three models download from the Hugging Face and torch
hubs on the first run and are read from disk after that.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/) if you do not have it.
2. Clone this repo and enter it.
3. Build the environment:
   ```bash
   uv sync
   ```
4. Drop your audio files into `data/audio_in/`, or open `main.py` and set
   `AUDIO_DIR` (near the top) to another folder.
5. Run it:
   ```bash
   uv run main.py
   ```

The first run downloads the models (about 0.7 GB) into `models/`. Later runs find
them on disk and skip the download. The results land in
`data/output/audio_qc_results.json`, and the speech-only audio for each file lands
in `data/output/speech/` (set `SPEECH_OUTPUT_DIR` to `None` in `main.py` to skip
saving the audio).

### Formats and sample rates

**Any sample rate works.** A 44.1 kHz, 48 kHz or any other clip is resampled to
16 kHz on load, so you do not have to convert anything first.

**Most formats work too.** wav, flac, ogg, mp3, aiff and a few more read directly
through soundfile. Everything else (m4a, aac, mp4, mov, opus, wma, mkv, webm and
so on) is decoded with `ffmpeg`, so install it if you use those
(`brew install ffmpeg` on a Mac). The loader is not limited to a fixed list: any
container ffmpeg can read works, and the audio track is pulled from a video file
the same way. `audio_utils.AUDIO_EXTS` is the set of extensions the tool looks for
when it scans your folder; add one there if you have a format with an uncommon
extension.

## The pipeline

```
                     one audio file (any common format)
                                  │
                     load as 16 kHz mono float32
                                  │
                     Silero VAD: find the first speech
                                  │
                     take one minute from there
                     (leading silence trimmed off)
                                  │
            ┌─────────────────────┴───────────────────────┐
            │                                              │
   remove the quiet                             the minute as is
   (speech only)                                (quiet kept)
            │                                              │
   ┌────────┴─────────┐                          ┌─────────┴──────────┐
   │                  │                          │                    │
 group into        all speech joined         WADA-SNR           PESQ quality
 utterances                                   (dB)              (SQUIM, ~1.0..4.5)
   │                  │                          │                    │
 each utterance    whole-file AVD            one value            one value
 scored (AVD)      (combined)
   │                  │
 min·mean·max·sd   one combined
 per axis          arousal/valence/dominance
            │                  │               │                    │
            └──────────────────┴───────────────┴────────────────────┘
                                  │
                     write one block per file to
                  data/output/audio_qc_results.json
```

### One minute in, two paths

Silero VAD finds the first speech and the leading silence is trimmed off. The
pipeline then reads **one minute** from that point (`audio_utils.CLIP_SECONDS`), or
less when the file ends sooner. Starting at the first speech means a file with a
long silent intro does not waste the minute on dead air. A minute is enough to
characterize a voice and a recording, and the cap keeps a long file fast. Both paths
start from that same minute and differ only on whether the quiet stays:

- **Transformer path (audEERING), quiet removed.** Most input is one speaker on one
  channel, so the quiet is just that speaker's pauses. The VAD speech runs (each
  grown by a 100 ms buffer, with touching runs merged, so nothing is clipped
  mid-word) feed the model two ways:
  - **Per utterance:** runs are grouped into utterances (a gap of **500 ms or
    more** is a clear end of speech and starts the next one), and each utterance is
    scored on its own.
  - **Whole file:** every run is joined back together into one speech-only signal
    and scored for the combined AVD. This joined signal is also saved to disk as a
    WAV (see **The output** below).
- **Quality path (WADA-SNR, PESQ), quiet kept.** These read the minute as is,
  because WADA measures the background noise between words and needs the silence.

The VAD runs once per file. In the output, `clip_start_sec` is where the minute
began (how much leading silence was trimmed), `clip_sec` is the minute that was read
(the quality path's input), and `speech_sec` is how much of it was speech (the
transformer's input). A recording with long pauses after it starts still gives the
transformer only a few seconds of speech, while the quality metrics see the whole
minute.

### Long clips within the minute

The audEERING and PESQ models are transformers and could not take a multi-minute
clip in one forward pass (it exhausts memory). The one-minute cap already keeps that
from happening, and within the minute anything still longer than **30 seconds** (the
speech-only signal, the one-minute PESQ clip, or a single long utterance) is scored
in 30-second windows whose scores are averaged with a weight per window length. A
clip at or under 30 seconds is one pass. WADA-SNR reads its minute directly, with no
windowing. A five-minute file scores in about 10 seconds on a laptop CPU; a short
clip takes a couple of seconds.

## The output

The tool writes two things: the JSON of stats, and one speech-only WAV per input
file. `data/output/audio_qc_results.json` maps each file name to its stats. For a
file with two utterances:

```json
{
  "my_clip.wav": {
    "duration_sec": 11.78,
    "clip_start_sec": 0.0,
    "clip_sec": 11.78,
    "speech_sec": 11.15,
    "audeering": {
      "num_utterances": 2,
      "per_utterance": {
        "arousal":   { "min": 0.2724, "mean": 0.351,  "max": 0.4297, "sd": 0.1112 },
        "valence":   { "min": 0.5089, "mean": 0.5338, "max": 0.5587, "sd": 0.0352 },
        "dominance": { "min": 0.3794, "mean": 0.4446, "max": 0.5098, "sd": 0.0922 }
      },
      "whole_file": { "arousal": 0.3962, "valence": 0.581, "dominance": 0.4764 }
    },
    "wada_snr_db": 26.88,
    "audio_quality_pesq": 1.44,
    "speech_wav": "data/output/speech/my_clip.wav"
  }
}
```

Notes:

- `duration_sec` is the whole file. `clip_start_sec` is where the minute began, the
  time of the first speech, so it is how much leading silence was trimmed off.
  `clip_sec` is the length of the minute that was read (at most 60), which the
  quality metrics use. `speech_sec` is how much of that minute was speech, which the
  transformer uses. A big gap between `clip_sec` and `speech_sec` means the minute
  had long pauses.
- `per_utterance` holds the **min, mean, max and sd** of each axis across the
  utterances in that minute. `sd` is the sample standard deviation. It is `null`
  when there is only one utterance (spread needs two), and every field is `null`
  when the minute has no speech.
- `whole_file` is the AVD over the minute's speech joined into one signal, in one
  pass, or a length-weighted average of 30-second windows when that speech is
  longer than 30 seconds.
- `wada_snr_db` and `audio_quality_pesq` are measured on the first-minute clip with
  the quiet kept, not on the speech-only signal.
- `wada_snr_db` is clamped to `[-20, 100]`. `100.0` means "no background noise
  found" (the metric saturates at the clean end). `null` means the clip was empty
  or silent.
- `audio_quality_pesq` is clamped to `[1.0, 4.5]`. `null` means the clip was too
  short to score (under a quarter second).
- `speech_wav` is the path to the saved speech-only audio: the minute's speech runs
  joined into one 16 kHz mono WAV, the same signal the whole-file AVD scores, with
  the quiet between words removed. The file mirrors the input's name under
  `data/output/speech/`, so a nested input keeps its own path. It is `null` when the
  minute had no speech, or when `SPEECH_OUTPUT_DIR` is `None` (no audio is saved).
- A file that fails gets `{"error": "..."}` in place of its stats, and the run goes
  on. Results are written after each file, so a long run is never lost if it stops.

## What each number means

- **Arousal / valence / dominance** run about 0 to 1. Arousal is calm to excited,
  valence is negative to positive, dominance is submissive to dominant.
- **WADA-SNR** reacts to background noise only. A high number is a quiet
  background; a low number is audible hiss, hum or room noise. It cannot tell apart
  two clean clips (both read near 100 dB).
- **PESQ** reacts to how the speech itself sounds: muffling, a cheap mic, room
  reverberation and noise together. A high number is clean and close-miked; a low
  number is a poor mic, a distant room or audible noise.

WADA-SNR and PESQ measure different things, so they can disagree. A clean but
muffled clip reads high on WADA and low on PESQ; a crisp clip with faint hiss reads
high on PESQ and lower on WADA.

## Files

| File | What it does |
|---|---|
| `main.py` | Entry point. Config at the top, the per-file loop, writes the JSON. |
| `audio_utils.py` | Reads audio as 16 kHz mono and chops it into utterances. |
| `avd.py` | The audEERING arousal / valence / dominance model. |
| `wada.py` | WADA-SNR. Self-contained, numpy only. |
| `quality.py` | PESQ quality from TorchAudio's SQUIM model. |
| `paths.py` | Points every model's cache at the local `models/` folder. |

## Models

| Metric | Model | Source |
|---|---|---|
| AVD | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | Hugging Face hub |
| Utterance chopping | Silero VAD (`snakers4/silero-vad`) | torch hub |
| Quality (PESQ) | SQUIM objective | TorchAudio |

Delete the `models/` folder to force a fresh download.
