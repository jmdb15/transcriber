# AI Transcriber — Project Plan

## 1. Project Overview

**Project name:** AI Transcriber  
**Application type:** Windows desktop application  
**Primary language:** Python 3.11+  
**Interface:** CustomTkinter  
**Architecture:** Modular, provider-based, cloud/local hybrid

### Objective

Build a desktop application that can:

- Capture audio playing through the Windows computer.
- Record microphone audio.
- Capture system audio and microphone audio together.
- Import existing audio recordings.
- Transcribe speech using cloud or local speech-recognition providers.
- Automatically fall back to local transcription when cloud transcription is unavailable or unsuitable.
- Clean transcripts with an LLM while preserving the speaker's original meaning.
- Let the user review and edit transcripts.
- Export transcripts to DOCX, TXT, and SRT.

The application is intended to assist with legitimate transcription work. Users must have permission to record and process the audio and must comply with client, platform, confidentiality, and applicable legal requirements.

---

## 2. Scope and Priorities

### MVP (first usable version)

The first usable release should support:

1. Importing an audio file.
2. Transcribing it through a cloud or local provider.
3. Falling back from cloud transcription to local transcription when configured.
4. Cleaning the transcript using an LLM.
5. Reviewing and editing the transcript.
6. Exporting the result to TXT and DOCX.

### Subsequent capabilities

- Windows system-audio capture using WASAPI loopback.
- Microphone recording.
- Simultaneous system and microphone recording.
- Long-recording chunking and speech-aware segmentation.
- Timestamped segments.
- Optional speaker diarization.
- SRT subtitle export.
- Recording and transcript history.
- Windows executable packaging.

Build and validate file-based transcription before implementing live audio capture. This keeps audio-device and desktop-recording complexity separate from the transcription pipeline.

---

## 3. Proposed Architecture

Keep audio capture, file handling, transcription, LLM processing, transcript editing, export, and the desktop UI independent.

```text
                    DESKTOP APPLICATION
                       CustomTkinter
                             |
                   Application Controller
                             |
             +---------------+---------------+
             |               |               |
         Audio Input     File Upload      Settings
             |               |               |
             +---------------+---------------+
                             |
                      Audio Processor
                             |
                    Voice Activity Detection
                             |
                       Chunk Manager
                             |
                   Transcription Manager
                             |
                  +----------+----------+
                  |                     |
             Cloud Provider        Local Provider
              FreeLLMAPI           Faster-Whisper
                  |                     |
                  +----------+----------+
                             |
                      Transcript Merger
                             |
                       AI Processing
                      (LLM Provider)
                             |
                     Transcript Editor
                             |
                       Export Manager
                             |
                    DOCX / TXT / SRT
```

### Architectural principles

- Use provider interfaces so cloud and local engines can be exchanged without changing the rest of the application.
- Use typed, validated data models for shared results.
- Keep UI code out of business logic.
- Run recording, transcription, and AI requests outside the UI thread.
- Keep local transcription available when internet access or cloud quota is unavailable.
- Avoid unnecessary infrastructure and abstractions.
- Preserve raw transcription separately from cleaned text.
- Make recording retention and deletion behavior explicit to the user.

---

## 4. Recommended Technology Stack

| Layer | Technology | Responsibility |
|---|---|---|
| Language | Python 3.11+ | Application implementation |
| Dependency management | uv | Virtual environment and packages |
| Desktop UI | CustomTkinter | Windows desktop interface |
| System audio capture | SoundCard | Windows audio loopback capture |
| Microphone capture | SoundCard or sounddevice | Microphone input |
| Audio conversion | FFmpeg | Format conversion and normalization |
| Voice activity detection | Silero VAD | Speech and silence detection |
| Local transcription | Faster-Whisper | Local speech recognition |
| Cloud transcription | FreeLLMAPI | Remote speech recognition, subject to API verification |
| LLM integration | OpenAI-compatible SDK, if supported | Transcript cleanup |
| Data validation | Pydantic v2 | Shared schemas and validation |
| Configuration | Pydantic Settings | Environment-based settings |
| Logging | Python logging | Diagnostics and error records |
| DOCX export | python-docx | Word document generation |
| Testing | pytest | Unit and integration tests |
| Packaging | PyInstaller | Windows executable |

### Documentation and references

- Faster-Whisper: https://github.com/SYSTRAN/faster-whisper
- SoundCard: https://soundcard.readthedocs.io/
- Silero VAD: https://github.com/snakers4/silero-vad
- CustomTkinter: https://customtkinter.tomschimansky.com/
- python-docx: https://python-docx.readthedocs.io/
- OpenAI audio API reference: https://platform.openai.com/docs/api-reference/audio
- Windows WASAPI loopback recording: https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording

**Integration caution:** Treat FreeLLMAPI as a configurable integration, not an assumed implementation. Before coding its adapter, verify its current transcription endpoint, authentication, supported models, audio formats, file-size limits, response schema, quotas, and error behavior. Do not assume that a provider's chat models support audio transcription.

---

## 5. Functional Requirements

### Module A — Audio Capture

#### System audio

- Detect available Windows audio output devices.
- Capture system playback through WASAPI loopback.
- Allow users to select an output device.
- Provide start, pause, resume, and stop controls.
- Display recording duration and recording state.
- Save recordings to a configured temporary or working directory.
- Handle device disconnection and recording interruptions.

#### Microphone

- Detect available microphones.
- Allow microphone selection.
- Record microphone audio independently.
- Provide input-level monitoring where practical.
- Handle unavailable or disconnected devices.

#### Combined capture

- Support simultaneous system-audio and microphone capture.
- Keep separate tracks where possible so sources can be processed independently.
- Record enough metadata to identify each source.
- Define how tracks are synchronized before implementing combined capture.

### Module B — Audio File Management

Support common formats, subject to FFmpeg availability:

- WAV
- MP3
- M4A
- FLAC
- OGG

Requirements:

- File picker and, if practical, drag-and-drop.
- Validate file type and readability.
- Detect duration, sample rate, channels, and file size.
- Convert unsupported formats to a transcription-compatible format.
- Report conversion and processing errors clearly.
- Show processing progress.
- Handle corrupted or empty files.
- Avoid loading entire long recordings into memory unnecessarily.

### Module C — Transcription Engine

Create a provider abstraction so the application is not coupled to one service.

Initial providers:

1. `FreeLLMAPIProvider`
2. `FasterWhisperProvider`

Suggested interface:

```python
from abc import ABC, abstractmethod


class BaseTranscriptionProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str):
        """Transcribe an audio file and return a normalized result."""
        raise NotImplementedError
```

The interface may later accept options such as language, timestamps, model, and task type. Keep the interface consistent across providers.

#### Transcription manager responsibilities

- Select the configured provider.
- Submit audio for transcription.
- Normalize provider-specific responses.
- Handle timeouts.
- Handle rate limits and quota exhaustion.
- Retry recoverable failures with bounded attempts and backoff.
- Trigger local fallback when configured and appropriate.
- Distinguish permanent failures from transient failures.
- Report provider and fallback status to the UI.
- Preserve the original provider response where useful for debugging.

#### Hybrid behavior

Initial strategy:

1. Attempt cloud transcription when cloud-first mode is selected.
2. If the cloud request fails for a recoverable or quota-related reason, use local Faster-Whisper when enabled.
3. Do not repeatedly retry permanent errors such as invalid credentials or unsupported formats.
4. Allow users to select local-only, cloud-only, or hybrid mode.
5. Never silently send confidential audio to a cloud provider. Make cloud processing explicit in settings and visible during processing.

#### Standardized result

Use a Pydantic model in the application. A conceptual result:

```python
{
    "text": "Hello, welcome to the meeting.",
    "language": "en",
    "segments": [{"start": 0.0, "end": 3.5, "text": "Hello, welcome to the meeting."}],
}
```

Do not pass loosely structured dictionaries throughout the application when a validated model is appropriate.

### Module D — Audio Processing, VAD, and Chunking

Long recordings should be processed in manageable pieces.

Requirements:

- Configurable chunk duration.
- Speech-aware chunk boundaries where practical.
- Voice activity detection.
- Small overlapping windows when appropriate.
- Preserve global timestamps when merging chunks.
- Maintain chunk ordering.
- Avoid duplicated or missing words at chunk boundaries.
- Track per-chunk status and errors.
- Support retrying an individual failed chunk.
- Avoid excessive memory use for multi-hour recordings.

Initial chunk duration: approximately 30–60 seconds, to be validated experimentally.

Do not assume a fixed chunk duration is optimal for every provider. Respect provider-specific file and request limits.

### Module E — AI Transcript Cleanup

Use a separate LLM provider abstraction. The LLM cleanup step is distinct from speech recognition.

Default output mode: **Clean Verbatim**.

| Mode | Behavior |
|---|---|
| Raw | Original ASR output, unchanged |
| Clean verbatim | Improve punctuation and capitalization; remove clearly unnecessary fillers where appropriate while preserving meaning |
| Edited | Improve readability while retaining the speaker's intended meaning |

Requirements:

- Correct punctuation and capitalization.
- Remove unnecessary filler words only when doing so does not change meaning.
- Preserve names, numbers, dates, amounts, and technical terminology.
- Do not invent missing words or statements.
- Do not guess inaudible content.
- Preserve the raw transcript for comparison.
- Allow users to compare raw and cleaned versions.
- Allow users to review and edit the cleaned transcript.
- Make the cleanup prompt configurable.

The LLM must not be treated as an authority for recovering words that the speech recognizer could not hear. Uncertain content should remain marked for human review rather than being fabricated.

### Module F — Transcript Editor

Provide an interface to:

- View the transcript.
- Edit text manually.
- Search within the transcript.
- Review individual timestamped segments.
- Compare raw and cleaned transcripts.
- Reprocess selected portions where practical.
- Copy the complete transcript.
- Save edits.
- Flag uncertain words or passages for review.

Speaker diarization is an optional later feature. Do not make it a blocker for the MVP.

### Module G — Export Manager

#### DOCX

Support:

- Document title.
- Recording metadata where appropriate.
- Transcript content.
- Optional speaker labels.
- Optional timestamps.
- Readable paragraph formatting.

#### TXT

- Plain text transcript.
- Optional timestamps and speaker labels.

#### SRT

- Sequential subtitle numbering.
- Start and end timestamps.
- Subtitle text.
- Correct SRT timestamp formatting.

Allow the user to choose whether timestamps and speaker labels are included where applicable.

---

## 6. Proposed Project Structure

```text
ai_transcriber/
│
├── src/
│   └── ai_transcriber/
│       ├── main.py
│       │
│       ├── core/
│       │   ├── config.py
│       │   ├── logging.py
│       │   └── exceptions.py
│       │
│       ├── audio/
│       │   ├── system_capture.py
│       │   ├── microphone_capture.py
│       │   ├── audio_processor.py
│       │   ├── audio_converter.py
│       │   └── chunk_manager.py
│       │
│       ├── transcription/
│       │   ├── base.py
│       │   ├── manager.py
│       │   ├── schemas.py
│       │   └── providers/
│       │       ├── __init__.py
│       │       ├── freellmapi.py
│       │       └── faster_whisper.py
│       │
│       ├── ai/
│       │   ├── base.py
│       │   ├── manager.py
│       │   ├── transcript_cleaner.py
│       │   └── prompts.py
│       │
│       ├── transcripts/
│       │   ├── merger.py
│       │   ├── editor.py
│       │   └── history.py
│       │
│       ├── exporters/
│       │   ├── docx_exporter.py
│       │   ├── txt_exporter.py
│       │   └── srt_exporter.py
│       │
│       └── ui/
│           ├── app.py
│           ├── recording_view.py
│           ├── transcription_view.py
│           ├── editor_view.py
│           └── settings_view.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
├── recordings/
├── transcripts/
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

The structure is a starting point, not a requirement to create every file immediately. Add files as their responsibilities are implemented. Avoid empty modules and unnecessary layers.

---

## 7. Development Phases and Acceptance Criteria

### Phase 1 — Project Foundation

Tasks:

- Initialize the project using `uv`.
- Configure dependencies in `pyproject.toml`.
- Configure Pydantic Settings.
- Add `.env.example` and `.gitignore`.
- Configure application logging.
- Define shared exceptions and initial schemas.
- Create the application entry point.
- Create the initial package structure.

Acceptance criteria:

- Dependencies install successfully on Windows.
- Application starts successfully.
- Configuration loads from environment variables.
- Missing optional API credentials do not prevent local-only startup.
- Logs are written to an appropriate location.
- A basic test can import the application modules.

### Phase 2 — File-Based Transcription

Tasks:

- Implement the transcription provider interface.
- Verify FreeLLMAPI's current transcription API.
- Implement the FreeLLMAPI adapter.
- Implement the Faster-Whisper adapter.
- Implement the transcription manager.
- Implement cloud/local/hybrid provider selection.
- Add basic audio file selection or a simple test entry point.
- Normalize provider responses.

Acceptance criteria:

- A supported audio file can be transcribed using either provider.
- Both providers return the same normalized result structure.
- Provider errors are handled clearly.
- Hybrid fallback works when a cloud request fails for a fallback-eligible reason.
- Provider logic is testable without real API calls.

### Phase 3 — Audio Capture

Tasks:

- Implement Windows system audio capture.
- Implement microphone recording.
- Add device discovery and selection.
- Add start, pause, resume, and stop controls.
- Implement recording status and duration.
- Save and clean up temporary audio files safely.

Acceptance criteria:

- System audio can be recorded and saved.
- Microphone audio can be recorded and saved.
- Device errors are handled without crashing the application.
- Recording does not block the UI.
- Combined capture is synchronized or clearly documented as separate tracks.

### Phase 4 — Audio Processing and Chunking

Tasks:

- Implement audio conversion and normalization.
- Integrate VAD.
- Implement configurable chunking.
- Preserve chunk offsets and timestamps.
- Implement chunk processing and ordering.
- Implement transcript merging.
- Add per-chunk retry and error tracking.

Acceptance criteria:

- Long recordings can be processed in chunks.
- Segment timestamps correspond to the original recording timeline.
- Chunk boundaries do not create avoidable duplicate or missing text.
- A failed chunk can be retried without repeating successful chunks.

### Phase 5 — AI Transcript Cleanup

Tasks:

- Implement the LLM provider interface.
- Implement the cleanup manager.
- Create the clean-verbatim prompt.
- Preserve raw and cleaned transcripts.
- Add comparison and review support.
- Add safeguards for names, numbers, dates, and technical terms.

Acceptance criteria:

- Cleanup does not overwrite the raw transcript.
- Users can compare both versions.
- The cleanup process does not intentionally invent missing content.
- LLM failures do not destroy the original transcription.
- The user can edit the final transcript.

### Phase 6 — Desktop Interface

Tasks:

- Build the main application window.
- Add the recording dashboard.
- Add device selection.
- Add audio file upload.
- Add transcription progress and status.
- Add the transcript editor.
- Add settings for providers, models, and cleanup.
- Add clear recording and cloud-upload indicators.

Acceptance criteria:

- The main workflow can be completed through the desktop UI.
- Long-running tasks do not freeze the UI.
- Errors and progress are visible.
- The user can distinguish local and cloud processing.

### Phase 7 — Export and Quality Assurance

Tasks:

- Implement DOCX export.
- Implement TXT export.
- Implement SRT export.
- Add unit tests.
- Add integration tests.
- Test provider fallback.
- Test long recordings and interrupted operations.
- Optimize memory and processing.
- Package the application with PyInstaller.

Acceptance criteria:

- Exported files open correctly.
- SRT timestamps are valid.
- Tests cover core business logic and failure scenarios.
- The application can be packaged and launched on a Windows machine.
- API keys and private recordings are not accidentally bundled into the executable.

---

## 8. Engineering Constraints and Decisions

| Concern | Decision |
|---|---|
| UI responsiveness | Never perform transcription or blocking recording operations on the UI thread |
| Audio capture | Run independently from UI components |
| Long recordings | Process in chunks |
| API quotas | Support local fallback |
| API failures | Use bounded retries and appropriate backoff |
| Configuration | Use environment variables and typed settings |
| GPU | Optional acceleration; CPU fallback should be considered |
| Persistence | Local storage initially |
| Security | Keep API keys out of source control |
| Testing | Mock external APIs |
| Privacy | Obtain recording permission and make cloud uploads visible |
| Infrastructure | No Redis, Celery, PostgreSQL, or FastAPI in the initial desktop version unless justified |

Additional considerations:

- Keep the application useful without internet access through local transcription.
- Do not silently upload confidential recordings.
- Make audio retention and deletion configurable.
- Do not delete original recordings until the user has chosen a retention policy.
- Do not claim that AI-generated transcripts are guaranteed accurate.
- Include a human review step before delivering paid transcription work.

---

## 9. Testing Strategy

Prepare a small, legally usable collection of audio recordings with manually verified reference transcripts.

Test cases:

1. One person speaking clearly.
2. Two people having a conversation.
3. Different English accents.
4. Background noise.
5. Technical terminology.
6. Long recordings.
7. Filipino-English mixed speech.
8. Speech containing numbers, dates, names, and amounts.
9. Audio with pauses and interruptions.
10. Corrupted, silent, or unsupported audio files.

Measure:

- Word Error Rate (WER).
- Processing time.
- Cloud API usage and cost or quota consumption.
- Memory usage.
- GPU utilization.
- Chunk-merging accuracy.
- Timestamp accuracy.
- Transcript-cleanup accuracy.

Use manually verified transcripts as ground truth. Do not evaluate accuracy only by whether the output looks readable.

---

## 10. Working with Multiple AI Coding Models

Use one canonical Git repository and one agreed project plan. Different models can have different responsibilities, but they must work against the same architecture and current code.

Suggested responsibilities:

| Model role | Responsibility |
|---|---|
| Architect | Review architecture and identify design flaws |
| Primary coding model | Implement the current development phase |
| Code reviewer | Review correctness, maintainability, and edge cases |
| Debugging model | Investigate errors and propose fixes |
| Testing model | Generate test cases and identify missing coverage |

When switching models:

- Provide the current `plan.md`.
- Provide the relevant existing source files.
- State the current development phase.
- Describe what has already been implemented.
- Include test results and known issues.
- Ask the model to inspect existing code before modifying it.
- Do not allow a model to replace working modules without explaining why.

---

## 11. Master Prompt for AI Coding Assistants

Use the following prompt when starting a new conversation with another AI coding model.

### Role

Act as a Senior Python Software Architect and Developer. Help me build a production-quality, modular Windows desktop application for AI-assisted audio transcription.

I want to develop this incrementally. Do not generate the entire application in one response.

### Project Objective

Build a Python desktop application that captures system audio, records microphone input, or imports existing audio files, then transcribes speech into text using a hybrid cloud/local transcription architecture.

The application should also use an LLM to clean and format generated transcripts while preserving their original meaning.

### Technology Stack

- Python 3.11+
- uv
- CustomTkinter
- SoundCard
- sounddevice where appropriate
- FFmpeg
- Silero VAD
- Faster-Whisper
- FreeLLMAPI, subject to API verification
- OpenAI-compatible SDK where supported
- Pydantic v2
- Pydantic Settings
- python-docx
- pytest
- PyInstaller

### Core Requirements

Implement the functional requirements, architecture, and development phases specified in this plan.

Keep audio capture, transcription, AI processing, and document generation independent of the desktop UI.

### Engineering Requirements

- Use type hints.
- Follow PEP 8.
- Use asynchronous processing or worker threads where appropriate.
- Never block the desktop UI.
- Implement meaningful exception handling.
- Keep API keys in environment variables.
- Write unit tests for business logic.
- Mock external providers during testing.
- Keep the application usable without internet access through local transcription.
- Do not introduce Redis, Celery, PostgreSQL, or FastAPI unless a concrete requirement justifies them.
- Avoid premature optimization.
- Do not invent API endpoints or assume provider capabilities. Verify current documentation first.

### How I Want You to Work

1. Review the project plan and suggest necessary improvements.
2. Explain important technical decisions.
3. Work on one development phase at a time.
4. Before writing code, explain which files will be created or modified.
5. Provide complete, executable code for each requested file.
6. Explain how to run and test each implementation on Windows.
7. Include necessary dependency updates.
8. Do not silently omit code or use unexplained placeholders.
9. Do not proceed to the next phase until the current phase has been tested.
10. Maintain consistency with the existing project structure and previously implemented code.

### First Task

Start with Phase 1 only.

Provide:

- Finalized project structure.
- Dependency recommendations.
- `pyproject.toml`.
- `.env.example`.
- `.gitignore`.
- Configuration implementation.
- Logging implementation.
- Application entry point.
- Initial tests.

Explain how to initialize, install dependencies, run, and verify the project on Windows using `uv`.

Do not implement later phases yet.

---

## 12. Immediate Next Steps

The recommended first implementation sequence is:

1. Create the repository and `plan.md`.
2. Initialize the project using `uv`.
3. Implement configuration and logging.
4. Create the application entry point.
5. Verify startup and run initial tests.
6. Commit the working foundation.
7. Begin Phase 2 with file-based transcription.

**Key development rule:** Keep this plan updated as implementation decisions change. If a technical limitation requires changing the architecture, document the reason and update the relevant acceptance criteria before proceeding.
