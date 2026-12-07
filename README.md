# AI Transcriber

Windows desktop application for AI-assisted transcription. It records or imports audio,
transcribes it with a local or cloud engine, optionally cleans the text with an LLM, and
exports DOCX, TXT or SRT.

Three ways to feed it:

| Mode | What it captures | Typical use |
|---|---|---|
| **Microphone** | an input device through `sounddevice` | meetings, dictation, voice notes |
| **System audio** | WASAPI loopback through `SoundCard` | talks, videos, browser playback |
| **File import** | WAV, MP3, M4A, FLAC, OGG, OPUS, MP4, MKV, WEBM | recordings you already have |

Live transcription runs continuously: audio is cut at silence every few seconds, each
window is transcribed, and the text appears (with timestamps) while the audio is still
playing. With **Type into the focused app** enabled, finalized text is typed into whichever
window has focus — Notepad, a chat box, or a browser text area — so you can transcribe a
website straight into the tool you are working in.

`plan.md` is the original brief. `freebuff_plan.md` is the authoritative, reviewed plan and
records what is delivered, what was measured, and what is not.

## Requirements

- Windows 10/11
- [uv](https://docs.astral.sh/uv/) (manages Python 3.12 itself — no system install needed)

No FFmpeg install is needed: decoding uses PyAV, which bundles the FFmpeg libraries.

## Setup and run

```bash
uv sync                          # create .venv and install dependencies
uv run ai-transcriber --check    # validate config, create folders, list devices/providers
uv run ai-transcriber            # open the desktop window
```

`--check` is the headless startup test: it resolves settings, creates
`%LOCALAPPDATA%\AITranscriber\{logs,recordings,transcripts,models,tmp}`, reports provider
and device availability, and exits 0 without showing a window.

### Command line

```bash
uv run ai-transcriber --devices                          # microphones and loopback endpoints
uv run ai-transcriber --transcribe talk.mp3               # headless file transcription
uv run ai-transcriber --transcribe talk.mp3 --format srt  # also export
uv run ai-transcriber --transcribe talk.mp3 --engine cloud --output talk.txt --format txt
uv run ai-transcriber --live --source system              # live system audio to stdout
uv run ai-transcriber --live --source microphone --type   # live mic, typed into the focused app
```

`--engine cloud` grants consent for that one run only; the GUI grants nothing implicitly.

## Using the window

- **Live** — pick Microphone or System audio, pick a device, press *Start listening*.
  With auto-type on, a countdown gives you time to click the target window before typing
  begins. Pause stops recording without losing the transcript; Stop flushes the last
  window and saves the recording.
- **Files** — choose a file, pick Auto / Local / Cloud, transcribe with a progress bar and a
  Cancel button.
- **Transcript** — edit the text, run the LLM cleanup, save it, or export TXT / DOCX / SRT.
- **History** — every transcript is in `history.db` with its engine, model and timings.
- **Settings** — resolved configuration, provider availability, folders, and warnings.

## Configuration

Settings come from `AIT_*` environment variables and an optional `.env` file. Copy
`.env.example` to `.env` and edit it. With no `AIT_*` values at all the application starts in
**local-only** mode; missing cloud credentials produce warnings, never errors.

```bash
cp .env.example .env
```

Notable keys: `AIT_CAPTURE_SOURCE`, `AIT_INPUT_DEVICE`, `AIT_LOOPBACK_DEVICE`,
`AIT_LIVE_CHUNK_SECONDS`, `AIT_AUTO_TYPE_ENABLED`, `AIT_AUTO_TYPE_DELAY_SECONDS`,
`AIT_LOCAL_MODEL_SIZE`, `AIT_TRANSCRIPTION_MODE`, `AIT_CLOUD_CONSENT`.

## Tests

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Layout

```text
src/ai_transcriber/
  main.py                     entry point: GUI, --check, --devices, --transcribe, --live
  services.py                 wires manager, history and cleanup for both entry points
  core/config.py              typed settings, derived paths, startup warnings
  core/exceptions.py          error taxonomy: retryable vs fallback-eligible
  core/logging.py             console + rotating file logging, idempotent
  core/tasks.py               worker threads + widget.after marshalling
  audio/backends.py           mic (sounddevice) and loopback (SoundCard) capture
  audio/recorder.py           WAV writing, levels, pause, duration
  processing/audio_io.py      PyAV decode/resample/probe, silence trimming
  transcription/vad.py        RMS voice detection and silence-cut search
  transcription/chunking.py   provider-capped, silence-snapped chunk plans
  transcription/merge.py      offset shift, ordering, overlap clamp, dedupe
  transcription/manager.py    selection, retries, fallback, per-chunk status
  transcription/providers/    faster-whisper (local), FreeLLMAPI (cloud)
  live/session.py             rolling capture -> cut -> transcribe -> emit -> type
  output/typewriter.py        SendInput Unicode typing into the focused window
  ai/cleanup.py               batched LLM cleanup with insertion/number checks
  storage/database.py         SQLite history (transcripts, segments, jobs)
  export/exporters.py         TXT, DOCX, SRT
  ui/app.py                   the desktop window
tests/unit/                   190 tests, providers and audio faked at the boundary
```

## Privacy

- Audio never leaves the machine unless cloud transcription is selected **and**
  `AIT_CLOUD_CONSENT=true`, and the active engine is shown in the header at all times.
- Recordings are kept by default (`AIT_RETENTION=keep`).
- API keys are `SecretStr`, never printed in settings output, logs or exports.
- Auto-type is opt-in and types only into another application's focused window; it refuses
  to type into its own window.
- Transcripts are machine-generated and need human review before delivery to a client.
  Use this tool only for audio you are permitted to record and process.
