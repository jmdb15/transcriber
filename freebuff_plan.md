# AI Transcriber — Implementation Plan (reviewed)
(by Freebuff)

**Status:** authoritative. Supersedes `plan.md`, which is kept unchanged as the original
brief. Where the two disagree, this file wins; if a later limitation forces another change,
record it here before writing the code.

**Revision 3 — built.** Revision 2 was review-based; revision 3 records what was actually
implemented, the two capabilities added at the user's request (live capture from the
microphone and from system audio, and typing a live transcript into whichever application
has focus), the deviations that proved necessary, and the first measurements from this
machine. Every phase except packaging is delivered and tested.

---

## 1. What changed from v1, and why

| # | v1 said | v2 says | Reason |
|---|---|---|---|
| 1 | Python 3.11+ | **Python 3.12, pinned** (`>=3.12,<3.13`) | The machine's `python` on PATH is 3.10 (below the floor; faster-whisper 1.3.0 dropped 3.10). 3.14 is installed but pushes `av`, `ctranslate2` and `onnxruntime` onto their newest wheels. 3.12 has the widest stable wheel coverage. Interpreter is uv-managed (`uv python install 3.12`). |
| 2 | FFmpeg for conversion | **PyAV** (`av`, bundles FFmpeg libraries); system FFmpeg optional | No FFmpeg on PATH or in `C:\ffmpeg`. `av` is already pulled in by faster-whisper, so decoding WAV/MP3/M4A/FLAC/OGG needs no external binary. A CLI binary is only needed if we ever shell out — `imageio-ffmpeg` provides one; PyInstaller must bundle whichever we use. |
| 3 | SoundCard **or** sounddevice for capture | **SoundCard for system loopback, sounddevice for the mic**, both behind one `AudioCaptureBackend` protocol | `sounddevice.WasapiSettings` exposes only `exclusive`, `auto_convert`, `explicit_sample_format` — no loopback option. System capture therefore needs SoundCard or PyAudioWPatch. Keeping both behind a protocol lets either be replaced without touching the recorder. |
| 4 | Local provider = Faster-Whisper, size unspecified | **`small`, int8, CPU** default; `medium` only after a measured throughput check | No NVIDIA GPU (`nvidia-smi` absent). CPU throughput is unmeasured on this machine and must not be assumed; `medium` is offered only if it exceeds 1× realtime on the 5-minute fixture. |
| 5 | `BaseTranscriptionProvider.transcribe(audio_path)` | Adds **`max_upload_bytes`, progress callback, cancellation, `offset_seconds`**, typed return | Without a declared upload cap the chunk manager cannot stay under the 25 MB free-tier limit, and without progress/cancel the UI either freezes or must special-case each provider. |
| 6 | Chunk size "30–60 s, to be validated" | **`chunk_target = min(AIT_CHUNK_TARGET_SECONDS, provider cap)`**, snapped to silence | A fixed duration ignores provider limits (25 MB ≈ 13 min of 16 kHz mono WAV, far more for MP3/Opus) and can split words mid-utterance. |
| 7 | "Avoid duplicate text at boundaries" | **Cut on detected silence; no overlap window.** If a provider still needs overlap, dedupe by trimming the repeated prefix | Silence-aligned cuts remove the need for overlap dedupe in the common case, which is far simpler to verify than fuzzy text matching. |
| 8 | SRT export listed unconditionally | **SRT requires timed segments**; when a provider returns plain text, segments are synthesized from chunk boundaries and `srt_ready` is reported honestly | Several cloud models return a single text blob. Silently producing an SRT with invented timings would be wrong. |
| 9 | "Don't block the UI" | **One `TaskRunner`**: every job on a worker thread, every UI mutation marshalled back through `widget.after()` | An architectural rule with no named mechanism is violated per-view. One implementation is testable; five are not. |
| 10 | Persistence "local storage initially" | **SQLite (`data_dir/history.db`)**, one row per transcript holding raw text, cleaned text, provider, model, timings, and the audio path | Deterministic schema, stdlib only, queryable, and no file gluing between a JSON index and sidecar text files. |
| 11 | Cleanup prompt "must not invent words" | **Enforced**: token-budgeted batching + post-hoc diff where inserted content is flagged `uncertain` for review | An instruction in a prompt is a hope; a diff is a check. The raw transcript is never mutated, and a failed cleanup leaves it intact. |
| 12 | FreeLLMAPI assumed as a service | **Self-hosted Docker router** at `localhost:3001/v1`, user supplies provider keys to the router, `ProviderUnavailableError` covers "Docker not running" | Verified: it is an MIT-licensed TypeScript router (not a hosted SaaS). Connection-refused on localhost is a normal, fallback-worthy state, not a crash. Note `freellmapi.co` (router) ≠ `freellmapi.ai` (hosted, chat-only) — this plan means the router. |
| 13 | Cloud-first by default in hybrid | **`cloud_consent=false` default**; cloud runs require an explicit acknowledgement, and the active engine is visible in the UI at all times | Confidential audio must never leave the machine because a default was convenient. |
| 14 | `.venv` inside the project, models wherever | **All user data under `%LOCALAPPDATA%\AITranscriber`** (logs, recordings, transcripts, models, history) | Survives an executable update, stays out of the repo and out of a PyInstaller bundle, and avoids filling a 90%-full system drive with model caches in the project folder. |
| 15 | v1 had no live mode | **Live transcription** from the microphone or system audio: a rolling buffer cut at silence every `AIT_LIVE_CHUNK_SECONDS`, each window transcribed and emitted with absolute timestamps | Requested by the user. It reuses the same capture backends, VAD, chunk decisions and providers as file jobs, so there is one transcription path to test rather than two. |
| 16 | v1 only exported | **Optional typing into the focused application** (`SendInput` + `KEYEVENTF_UNICODE`) so a live transcript lands in Notepad or a browser text area | Requested by the user: it is what makes "transcribe a website live" useful. Off by default because it drives real keyboard input. |
| 17 | Silero VAD | **Energy (RMS) VAD**, same silence-cut interface | Silero needs an extra ONNX model download plus `onnxruntime` at runtime for a decision an RMS threshold makes well enough on 16 kHz capture. The choice is confined to `transcription/vad.py`. |
| 18 | four data folders | **five folders plus scratch**: `{logs,recordings,transcripts,models,tmp}` | Chunk WAVs need a home that is neither the user's recordings folder nor a temp directory on another drive. |
| 19 | — | **Focus countdown instead of a global hotkey** | A `RegisterHotKey` hook is another privileged integration for the same flow; a configurable countdown (default 3 s) lets the user click the target window first. |
| 20 | `INPUT` declared with only the keyboard member | **Full Win32 `INPUT`** (`MOUSEINPUT` + `KEYBDINPUT` + `HARDWAREINPUT`): 40 bytes on 64-bit Windows, 28 on 32-bit, asserted in `test_typewriter.py` | `SendInput` fails with `ERROR_INVALID_PARAMETER` unless `cbSize` is exactly `sizeof(INPUT)`, and that size is set by `MOUSEINPUT`, not by the keyboard member. A 32-byte struct made Windows reject every keystroke, so auto-type looked enabled but typed nothing. Failures now also report `GetLastError`. |
| 22 | Relied on the window thread's COM apartment | **Every thread that touches SoundCard calls `CoInitializeEx`** (multithreaded, idempotent) before enumerating or recording, and a configured device name is opened directly when enumeration comes back empty | Capture is started from `TaskRunner`'s worker thread. There WASAPI enumeration failed with `CO_E_NOTINITIALIZED` (0x800401F0) on every attempt while the window thread listed both loopbacks, so the user got "No system audio device is available." from a machine that has two loopback endpoints. |
| 23 | Live windows were cut at the chunk limit (6 s) or at silence inside the last 55% of it | **Cut at the first pause after ~1.5 s** (`EARLY_CUT_SECONDS`); the chunk limit is used only when speech never pauses | Measured here: every live window costs ~3.5–5.5 s of CPU whatever its length (1.4 s of audio took 4.2 s; 12 s took 4.9 s — the encoder pads to 30 s), so latency was dominated by *waiting* for six seconds of audio to accumulate. A finished sentence now leaves the buffer at the next pause, which is the 5–10 s delay the user reported for dictation. |
| 24 | Typing only with `SendInput` + `KEYEVENTF_UNICODE`, one character at a time | **Paste first** (clipboard text + `Ctrl`+`V` with the modifier, letter and release in three separate `SendInput` calls, previous clipboard text restored afterwards); synthetic typing remains the fallback for a clipboard that cannot be opened or holds non-text data | The user's typed output arrived as `eeeeeeeeeeeout.`, `lllllllllllllllll pppppppppppppy` and `................And you let it pen.` while the transcript saved from that same session was clean (`He got takeout. I got assaulted. And you let it happen.`), so the keystrokes were dropped, reordered and repeated by the receiving application. A paste is one atomic insertion; injecting `Ctrl` and `V` in a single batch also makes the target read the modifier as already released, so `v` arrives alone. |
| 25 | Whisper primed with nothing | **`initial_prompt` = ordinary punctuated prose** (`PUNCTUATION_PROMPT`) | The user reported punctuation about 80% correct. Whisper copies the style of its prompt, and short live windows with no context come back as lowercase run-on text; priming costs no decoding time. |
| 26 | Each live window decoded with no knowledge of the one before it (`condition_on_previous_text=False`, prompt = style primer only) | **`initial_prompt` = `PUNCTUATION_PROMPT` + the tail of the previous window's text** (`PROMPT_CONTEXT_CHARACTERS = 200`, `PROMPT_TAIL_CHARACTERS = 160` in the session) | The user reported punctuation about 80% correct. Measured on the sibling project's 52 s recording: windows cut mid-sentence came back as `…His phone contains evidence in text` / `Photos and notes…`, so the joined text restarted a sentence where the speaker had not finished one. Feeding the previous tail back makes Whisper continue the sentence instead of starting a new one (measured: 21.6 → 23.1 punctuation marks per 100 words, 31 → 33 sentence ends, and `not to mention` / `depriving him of…` now join into one sentence). Costs no decoding time. Reset on start and on pause, because paused audio is never transcribed. |
| 27 | Silence cut taken at the **middle** of the longest quiet run | Cut at the **end** of the longest quiet run | The pause then stays inside the window of the sentence it belongs to and the next window starts on speech, so a pause is no longer split across two decodes. When the speaker stops, the run ends at the buffer end, so the window is still released immediately — the sub-second cut latency of delta 23 is unchanged (`test_finished_sentence_is_transcribed_before_a_full_chunk_arrives` still passes). |
| 21 | — | **Capture watchdog in the live session** | Two transcribed windows without any speech (or no frames at all after 8 s) produce one warning naming the device that was opened and explaining that only silence is arriving. A loopback endpoint that carries no audio — a monitor nothing plays to, or a browser using a different output — otherwise looks identical to a healthy session: flat meter, no text, no reason given. |

---

## 2. Verified environment (measured on the target machine)

| Item | Value | Consequence |
|---|---|---|
| OS / shell | Windows, Git Bash | all tooling runs through POSIX syntax |
| uv | 0.12.3 | project + interpreter management |
| Python (uv-managed) | **3.12.13** | the runtime used by `uv run` |
| Python on PATH | 3.10.0 | never used directly |
| Docker | 29.2.0 | the FreeLLMAPI router can run locally |
| GPU | none (`nvidia-smi` absent) | CPU-only inference |
| FFmpeg | absent | PyAV decoding; no shell-out |
| Disk | 46 GB free / 447 GB (90% used) | models live in `%LOCALAPPDATA%`, not the repo |

---

## 3. Architecture

```text
                 CustomTkinter views (ui/)
                          |
                   TaskRunner (worker thread + after() marshalling)
                          |
   +----------+-----------+-----------+-------------+
   |          |                       |             |
AudioCapture  FileImport          Settings      TranscriptEditor
   |          |                       |
   +----+-----+                       |
        |                             |
   AudioProcessor (PyAV decode, resample to 16 kHz mono) 
        |
   VadSegmenter (Silero) -> ChunkManager (silence-snapped, provider-capped)
        |
   TranscriptionManager  -- consent gate, retries, fallback, per-chunk status
        |                                     |
  FreeLLMAPIProvider                  FasterWhisperProvider
  (HTTP, /v1/audio/transcriptions)     (local, ctranslate2)
        +-----------------+-------------------+
                          |
                  TranscriptMerger (offset shift, order, dedupe)
                          |
                  CleanupManager (LLM, token-budgeted, diff-checked)
                          |
                  TranscriptRepository (SQLite: raw + cleaned)
                          |
                  ExportManager -> DOCX / TXT / SRT
```

Rules that hold everywhere:

- The UI never imports a provider and never blocks; it submits jobs and renders events.
- Nothing outside `transcription/providers/` knows a provider's name or payload shape.
- The raw transcript is written to SQLite before cleanup begins, and cleanup writes a new row.
- Cloud use is explicit, visible, and gated by `cloud_consent`.

Live capture reuses that stack rather than forking it: `live/session.py` receives frames from
the same `CaptureBackend`, cuts them with `transcription/vad.py`, transcribes through
`TranscriptionManager.transcribe_samples()` and emits `LiveEvent`s on a worker thread. When
auto-type is on, finalized text goes to `output/typewriter.py`, which types it into the
focused window and refuses to type into this application's own window.

---

## 4. Module contracts

```python
# transcription/base.py
class BaseTranscriptionProvider(ABC):
    name: str
    max_upload_bytes: int  # provider's real limit, e.g. 25 MB
    supports_timestamps: bool

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: Callable[[float], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptResult: ...
```

- Adapters translate every failure into `core.exceptions` (`AuthenticationError`,
  `InvalidRequestError`, `RateLimitError`, `QuotaExceededError`, `ProviderUnavailableError`,
  `ProviderTimeoutError`, `TransientProviderError`) and never leak `requests`/`httpx` errors.
- `TranscriptionManager.transcribe(path)` returns a `JobResult` with the chosen provider, the
  fallback that ran (if any), per-chunk status, and every warning raised on the way.
- Retries: bounded (`AIT_MAX_RETRIES`), exponential backoff with jitter, only for
  `is_retryable`. Fallback: only for `is_fallback_eligible` (never for auth/format errors).
- `CleanupManager.clean(raw_text, mode)` returns `CleanupOutcome(text, flagged_insertions)`.
- `ExportManager.export(result, path, *, format, include_timestamps, include_speakers)`.

---

## 5. Data model and storage

- `Segment(start, end, text, speaker?, uncertain)` — frozen, validated, absolute seconds.
- `TranscriptResult(text, language, segments, provider, model, audio_duration, created_at)`;
  `from_segments()` derives text; `srt_ready` reports whether SRT is honest.
- `AudioInfo(path, duration_seconds, sample_rate, channels, format, size_bytes)` with
  `size_mb` / `is_empty`.
- SQLite `history.db`: `transcripts(id, title, audio_path, provider, model, language,
  duration, raw_text, cleaned_text, cleanup_mode, created_at, updated_at)`, plus
  `segments(transcript_id, idx, start, end, text, speaker, uncertain)` and
  `jobs(id, transcript_id, kind, state, error, started_at, finished_at)`.
- File layout: `%LOCALAPPDATA%\AITranscriber\{logs,recordings,transcripts,models}\` +
  `history.db`, all overridable via `AIT_*_DIR`.

---

## 6. Chunking, timestamps, SRT

1. Decode with PyAV to 16 kHz mono PCM, streamed (never the whole multi-hour file in RAM).
2. Silero VAD marks speech; chunk boundaries are placed in the longest silence within
   ±25 % of the target duration.
3. Effective chunk duration = `min(AIT_CHUNK_TARGET_SECONDS, max_upload_bytes / bytes_per_second)`.
4. Each chunk is transcribed with `offset_seconds = chunk.start`; adapters shift segment
   timestamps before returning, so merged results carry global timestamps.
5. Merge asserts monotonic ordering and reports gaps; a failed chunk is retried alone and
   never causes successful chunks to be reprocessed.
6. If a provider returns no segments, the merger synthesizes one segment per chunk from its
   boundaries and the result is marked `supports_timestamps=False`; SRT export then warns.

---

## 7. Cleanup safety

- Batches are sized to the LLM's context budget (default: 3 000 characters per request),
  never the whole transcript at once.
- Prompt modes: `raw` (no call), `clean_verbatim` (punctuation, capitalisation, filler
  removal that preserves meaning), `edited` (readability).
- Post-check: compare token multisets of input and output; content present in the cleaned
  text but absent from the raw text is flagged and shown for review. Names, numbers, dates
  and amounts get a dedicated numeric/entity comparison.
- Failure policy: timeout, quota or malformed response keeps the raw transcript, surfaces a
  warning, and marks the cleanup step failed. Editing is always available afterwards.
- The prompt lives in `ai/prompts.py` and is user-overridable; overrides are stored next to
  `history.db` and are visible in settings.

---

## 8. Configuration reference

Implemented in `core/config.py` (all keys `AIT_*`, all optional, documented in `.env.example`):

| Group | Keys | Default |
|---|---|---|
| App | `AIT_APP_NAME`, `AIT_DATA_DIR`, `AIT_LOG_LEVEL`, `AIT_LOG_TO_FILE`, `AIT_LOG_MAX_BYTES`, `AIT_LOG_BACKUP_COUNT` | "AI Transcriber", `%LOCALAPPDATA%\AITranscriber`, INFO, true, 5 MB, 3 |
| Paths / retention | `AIT_RECORDINGS_DIR`, `AIT_TRANSCRIPTS_DIR`, `AIT_MODELS_DIR`, `AIT_RETENTION` | derived, `keep` |
| Transcription | `AIT_TRANSCRIPTION_MODE`, `AIT_CHUNK_TARGET_SECONDS`, `AIT_CHUNK_MAX_UPLOAD_MB`, `AIT_REQUEST_TIMEOUT_SECONDS`, `AIT_MAX_RETRIES` | local, 45 s, 20 MB, 180 s, 3 |
| Local engine | `AIT_LOCAL_MODEL_SIZE`, `AIT_LOCAL_DEVICE`, `AIT_LOCAL_COMPUTE_TYPE` | small, auto, int8 |
| Cloud | `AIT_FREELLMAPI_BASE_URL`, `AIT_FREELLMAPI_API_KEY`, `AIT_CLOUD_TRANSCRIPTION_MODEL`, `AIT_CLOUD_CONSENT` | `http://localhost:3001/v1`, unset, `whisper-large-v3-turbo`, false |
| Cleanup | `AIT_CLEANUP_MODE`, `AIT_LLM_BASE_URL`, `AIT_LLM_MODEL`, `AIT_LLM_API_KEY` | clean_verbatim, unset, unset, unset |

Invariants: missing credentials never prevent startup (they produce `startup_warnings()`);
API keys are `SecretStr` and never appear in `repr`, logs, or exports; invalid values raise
`ConfigurationError` naming the offending key.

---

## 9. Phases and acceptance criteria

### Phase 1 — Foundation ✅ implemented

Delivered: `pyproject.toml` (uv, Python 3.12, ruff/pytest config), `core/config.py`,
`core/exceptions.py`, `core/logging.py`, `transcription/schemas.py`, `main.py` with
`--version`/`--check`, `ui/app.py` shell, `.env.example`, `.gitignore`, `README.md`,
`tests/unit/*`.

Acceptance:
- `uv sync` installs on Windows with Python 3.12.13.
- `uv run ai-transcriber --check` exits 0, creates the data folders, prints resolved settings.
- Settings load from `AIT_*` and `.env`; no credentials ⇒ local-only with warnings.
- Logs land in `%LOCALAPPDATA%\AITranscriber\logs\ai_transcriber.log`, rotating, and a second
  `configure_logging` call does not duplicate handlers.
- `uv run pytest` imports every module and covers config, logging, schemas, error classification.
- No secret appears in a settings `repr` or in a log line.

### Phase 2 — File-based transcription ✅ delivered

`FasterWhisperProvider` (PyAV decode, CPU int8, models cached in `models/`),
`FreeLLMAPIProvider` (`/v1/audio/transcriptions`, multipart, pre-flight size guard) and
`TranscriptionManager` (selection, bounded retries with backoff, fallback, per-chunk status).

Acceptance: provider tests run against `httpx.MockTransport` with no network; a simulated
`ProviderUnavailableError` falls back to local; an `AuthenticationError` raises without
fallback; realtime factor measured and recorded below.

Measured on this machine (2026-12-07, CPU int8, 14.4 s spoken fixture):

| model | audio | wall clock (incl. first-use load) | throughput | transcript |
|---|---|---|---|---|
| `small` (default) | 14.4 s | 5.3 s after a 49 s one-off download/load | **2.71× realtime** | exact except "9.30" for "nine thirty" |
| `tiny` | 14.4 s | 0.8 s after load | **18.0× realtime** | exact except "930" for "nine thirty" |

`small` is therefore fast enough for live use on this CPU; `medium` stays gated until it is
measured. A 14.4 s file produced one chunk and three SRT cues (monotonic, non-overlapping).

### Phase 3 — Audio capture ✅ delivered

`MicBackend` (sounddevice) and `SoundCardLoopbackBackend` (SoundCard) behind one
`CaptureBackend` protocol, device discovery, `Recorder` with live level/duration, pause and
resume, timestamped files under `recordings/`, and `AudioDeviceError` on device loss.

Acceptance: verified on this machine's real devices — `--devices` found 6 microphones and
2 loopback outputs; a 4 s microphone capture and a 4 s system-audio capture both produced
playable 128 KB / 16 kHz mono WAVs. Live pause drops frames without advancing the clock
(unit-tested). Combined mic+system capture into two files is **not** implemented: the UI
captures one source at a time.

### Phase 4 — Processing and chunking ✅ delivered (energy VAD)

PyAV decode/resample to 16 kHz mono, RMS voice detection, silence-snapped chunk planning
under the provider's byte cap, offset-preserving merge with overlap clamping and boundary
dedupe, per-chunk retry and status.

Acceptance: chunk plans are contiguous, ordered and cap-respecting (unit-tested); a
19 s speech + 3 s pause fixture cuts inside the pause; merged timestamps are absolute
(verified in both file and live paths). The 30-minute peak-RSS measurement is **not** done.

### Phase 5 — Cleanup ✅ delivered

`ai/prompts.py`, `ai/cleanup.py` with 3 000-character sentence-aligned batches, `raw` /
`clean_verbatim` / `edited` modes, token-multiset insertion check, numeric check, and a
failure policy that keeps the raw batch.

Acceptance: unit-tested against a mock chat endpoint — invented words and numbers are
flagged; an HTTP 500 keeps the raw batch and surfaces a warning; `raw` mode makes no
request; a missing LLM returns the raw text with a warning. Not exercised against a live
LLM on this machine (none is configured).

### Phase 6 — Desktop UI ✅ delivered

Five tabs (Live, Files, Transcript, History, Settings) wired through one `TaskRunner`;
device pickers, level meter and timer, progress and cancel, editable transcript, cleanup,
TXT/DOCX/SRT export, history list, and an always-visible engine badge.

Acceptance: the window builds, lays out and switches tabs in a headless smoke test; every
long job is submitted to a worker thread and posted back with `widget.after`. On-screen
appearance and mouse interaction were **not** reviewed.

### Phase 7 — Export and packaging 🚧 partial

Exports delivered: TXT (plain or timestamped), DOCX (title, provenance line, review note
for low-confidence segments) and SRT (validated format, clamped to non-overlapping cues,
refused when the transcript has no timings). A real exported DOCX was reopened with
`python-docx` and a real SRT from this machine's audio passed the format checks.

Packaging (PyInstaller one-folder build) is **not** done: there is no `build.spec`, no
bundle test on a clean profile, and no Defender-exclusion note yet.

---

## 10. Testing and measurement

Fixtures (legally usable, transcribed by hand): single speaker; two-speaker conversation;
accented English; background noise; technical terms; 30-minute recording; Filipino–English
code-switching; numbers/dates/names/amounts; long pauses; corrupt, silent, unsupported files.

- Unit tests: business logic, with providers mocked at the HTTP/engine boundary.
- Integration tests: real local engine on short fixtures (marked `slow`).
- Current state: 211 unit tests, all passing (`uv run pytest -q`), lint and format clean.
- Measured so far: realtime factor (2.71× `small`, 18.0× `tiny`), chunk counts, SRT cue
  validity, export round-trip, live-window count on a 14.4 s fixture (2 windows, both exact).
- Live decode cost is **fixed per window** on this CPU, not proportional to length: `small`
  int8 on 3 s, 6 s and 12 s windows took 3.8 s, 3.6 s and 4.9 s (beam 5; beam 1 saved
  only 0.1–0.3 s because the 30 s-padded encoder dominates). That sets a ~3.5 s floor per
  emitted window and is why chunk *waiting*, not decoding, was the latency to fix.
- Cut latency is covered by `test_finished_sentence_is_transcribed_before_a_full_chunk_arrives`
  (2 s of speech then silence, 6 s chunk: transcript within 2.5 s). Cut *position* is
  covered by `tests/unit/test_vad.py` (end of the quiet run, and a pause still growing
  releases at the buffer end rather than waiting for the chunk limit).
- Punctuation continuity measured on a 52.4 s two-speaker clip (the sibling project's
  `live_sys.wav`, `small` int8, live cut logic replayed off-line): 21.6 punctuation
  marks / 100 words and 31 sentence ends without the prompt tail, 23.1 and 33 with it.
- **Not** verified: paste delivery into a real third-party window on this desktop — the
  test window could not take the foreground while the machine was in use, so only the
  clipboard round-trip, the batched shortcut and the sink's fallback were exercised.
- **Not yet measured**: WER against hand-written transcripts, 30-minute peak RSS, cloud
  quota per audio hour (no router configured), timestamp drift over long files, cleanup
  insertion counts on real LLM output.
- No accuracy claim is made from "the output looks readable"; WER against the manual
  transcripts is the only accepted measure.

---

## 11. Packaging

PyInstaller one-folder build: hidden imports for `customtkinter`, `soundcard`, `sounddevice`,
`ctranslate2`, `av`, `onnxruntime`, `silero` assets; `ffmpeg` binary only if still shelled
out to. Models are **downloaded on first use** into `%LOCALAPPDATA%\AITranscriber\models`
never bundled. `.env`, `recordings/`, `transcripts/` and `history.db` are excluded from the
build. First-run adds the Windows Defender exclusion note if model loading is slow.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| CPU-only `medium` too slow for hour-long files | ship `small`; gate `medium` behind the Phase 2 measurement; show estimated time before starting |
| FreeLLMAPI router not running / provider keys missing | `ProviderUnavailableError` ⇒ local fallback; settings screen shows router health |
| 25 MB cap silently truncating uploads | pre-flight size check per chunk against `max_upload_bytes`, hard error before send |
| SoundCard unmaintained | `AudioCaptureBackend` protocol; PyAudioWPatch is a drop-in second implementation |
| Chunk boundary word loss | silence-snapped cuts + merge gap report; fixture #10 covers pauses |
| LLM rewriting facts | diff check + flagged insertions + raw preserved; operator reviews before delivery |
| PyInstaller missing a native DLL | one-folder build tested on a clean profile in Phase 7; document the manual check |

---

## 13. Maintenance rule

Any deviation from this plan is recorded here, with the reason and the updated acceptance
criterion, before the code that depends on it is written.
