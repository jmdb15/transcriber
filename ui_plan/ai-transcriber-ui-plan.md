# AI Transcriber — Minimalist Dark Mode UI Plan & Specification

> **Instructions for attaching screenshots:** Replace each `[Attach Screenshot: ...]` block below with your screenshot for that view before handing off to your Python build team.

---

## Design Tokens (Minimalist Dark Mode)
- **Canvas background:** `#0B0C0E`
- **Left control rail / secondary strip:** `#0E1013`
- **Transcript / primary card surface:** `#111317`
- **Input / segmented track fill:** `#15181E` (hover `#1A1D24`)
- **Hairline border:** `rgba(255, 255, 255, 0.07)` (`#1F232B` in native desktop toolkits)
- **Primary accent (CTA, active toggle, focus ring):** `#5E9EFF` (hover `#78AEFF`, text on accent `#07090D`)
- **Semantic status colors:** Listening `#34D399` · Paused / Countdown `#FBBF24` · Saved Path `#C4B58D`
- **Text hierarchy:** Primary `#F3F4F6` · Secondary `#D1D5DB` · Muted `#8B919E` · Dim `#6B7280`
- **Typography:** Display `Plus Jakarta Sans` · UI Body `DM Sans` · Timers, Counters & Transcripts `JetBrains Mono` (`tabular-nums`)

---

## Global Top Bar (Persistent Across All Pages)
- **Left — Brand (`AI Transcriber`):** 4-bar waveform SVG mark + single-line title.
- **Center — Navigation Tabs (`Live`, `Files`, `Transcript`, `History`, `Settings`):** Single-line links; active tab displays a `2px` `#5E9EFF` bottom underline.
- **Right — `Export` button:** Downloads the currently active transcript (Live session or inspected transcript) as a `.txt` file. Disabled when there are 0 segments; briefly confirms `Exported`.

---

## Page 1: `Live`

`[Attach Screenshot: image_1.png]`

### Left Sidebar (`ControlRail`)
- **Audio source (`Microphone` / `System audio`):** Segmented toggle. Locked while listening or during countdown. Switching source updates the Input device dropdown to matching devices.
- **Input device (Dropdown + `Refresh` button):**
  - Dropdown selects the active microphone or system loopback output (e.g., `Speakers (3- Logi USB Headset H340)`).
  - **`Refresh` button:** Re-enumerates connected audio input devices and briefly displays `Updated`.
- **`Type into focused app` (Toggle switch):** Enables focus-delay countdown so captured speech can be typed into a target desktop window.
- **`Focus delay` (`-` / `3s` / `+` stepper, `0s`–`15s`):** Sets the countdown length before capture begins.
- **Helper caption:** `"Start, then click the target window (Notepad, browser...) during the countdown."`
- **Session Telemetry Footer** (unboxed `tabular-nums` key-value rows):
  - `Status`: `Stopped`, `Starting in Xs`, `Listening`, or `Paused`.
  - `Engine`: Active model from Settings (e.g., `Local · Small`).
  - `Segments`: Total number of transcript lines.
  - `Characters`: Total character count across all lines.
  - `Elapsed`: Live recording timer (`MM:SS`).
- **`Download Python UI (.zip)` button:** Downloads the Python CustomTkinter + PyWebView bundle.
- **`Download UI Plan (.md)` button:** Downloads this specification document.

### Main Stage (`LiveWorkspace`)
- **Transport Bar:**
  - **`Start listening`** (Primary `#5E9EFF` CTA): Starts the focus countdown (if enabled) or begins live capture immediately. Shows `Starting in Xs`, `Listening`, or `Resume listening` when paused.
  - **`Pause` button:** Pauses active capture or countdown without finalizing the session.
  - **`Stop` button:** Stops capture, generates the saved `.wav` path (if enabled in Settings), and logs the session into **History**.
  - **Audio Level Meter + Timer:** 24-bar segmented live acoustic level meter + monospace `MM:SS` timer.
- **Saved Recording Strip** (appears when stopped or when a session is loaded):
  - Shows `Saved recording · <full file path>`.
  - **`Copy path`:** Copies the recording path to clipboard (`Path copied`).
  - **`×`:** Dismisses the strip.
- **Transcript Toolbar:**
  - Header & counts: `Live transcript · <N> segments · <N> characters`.
  - **`+ Insert test phrase`:** Appends a sample phrase at the current timestamp.
  - **`Timestamps`:** Toggles inline `MM:SS` timecodes beside each line (synced with Settings).
  - **`Copy`:** Copies all lines as plain text (`Copied`).
  - **`Clear`:** Clears all lines from the Live canvas.
- **Inline-Editable Transcript Canvas:**
  - Every line is individually editable. Clicking any line turns it into an inline input; pressing `Enter` or blurring commits the edit and updates `Segments` / `Characters` counts (`Escape` cancels).
  - Active interim speech appears in muted italics below the last finalized line while listening.
  - *Python Note:* In CustomTkinter or PySide6, render each finalized segment as a row (`timestamp label` + borderless `CTkEntry` / `QLineEdit` inside a scrollable container) so every line remains directly editable.

---

## Page 2: `Files`

`[Attach Screenshot: image_2.png]`

- **Header + `Select audio files` button:** Opens a multi-file picker for `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, and video tracks.
- **Drag-and-Drop Dropzone:** Clicking or dragging files onto the dashed box queues them and runs transcription progress (`0%` → `100%`).
- **Queue Table (`File`, `Duration`, `Size`, `Status`, `Actions`):**
  - Displays filename, tabular duration (`MM:SS`), file size, and either a live progress bar or `Completed`.
  - **`Open` button** (completed rows): Opens that file's transcript in the **Transcript** page.
  - **Trash icon button:** Removes the file from the queue.

---

## Page 3: `Transcript`

`[Attach Screenshot: image_3.png]`

- **Header & Metrics Strip:** Shows active source title (`Live session` or opened filename) plus `segments`, `words`, `characters`, and duration.
- **Export Action Buttons:**
  - **`Copy text`:** Copies plain text to clipboard.
  - **`.TXT`:** Downloads plain text (`line\nline`).
  - **`.SRT`:** Downloads SubRip subtitle format (`HH:MM:SS,000 --> HH:MM:SS,000`).
  - **`.JSON`:** Downloads structured `{ title, segments }` JSON.
- **`Filter transcript lines...` search input:** Live client-side filter over visible segments.
- **`Timestamped` / `Continuous prose` segmented toggle:**
  - **`Timestamped`:** Displays each `MM:SS` timecode beside an always-editable inline input row.
  - **`Continuous prose`:** Combines all segments into a clean single-block reading view.

---

## Page 4: `History`

`[Attach Screenshot: image_4.png]`

- **`Search recordings or phrases...` input:** Filters past sessions by filename, device name, or spoken text inside segments.
- **`All` / `Microphone` / `System audio` segmented filter:** Filters sessions by audio source.
- **Sessions Table (`Recording`, `Source`, `Recorded`, `Duration`, `Chars`, `Actions`):**
  - Lists past sessions and newly stopped Live sessions.
  - **`Load` button:** Restores that session's lines and saved file path back into the **Live** workspace.
  - **Trash icon button:** Deletes the session from history.

---

## Page 5: `Settings`

`[Attach Screenshot: image_5.png]`

- **Local model (2×2 selector cards):**
  - `Tiny` (`75 MB · Fastest response`)
  - `Small` (`466 MB · Balanced accuracy`)
  - `Medium` (`1.5 GB · Higher accuracy`)
  - `Large v3` (`2.9 GB · Maximum accuracy`)
- **Recognition:**
  - **`Spoken language` dropdown:** `Auto-detect`, `English (US)`, `English (UK)`, `Japanese`, `Spanish`, `German`, `French`.
  - **`Voice activity sensitivity`:** Segmented selector (`Low`, `Balanced`, `High`).
  - **`Automatic punctuation` (Toggle):** Auto-capitalizes and punctuates segment boundaries.
  - **`Show timestamps in Live view` (Toggle):** Synced with the `Timestamps` toggle on the Live page.
- **Recordings storage:**
  - **`Save audio recordings` (Toggle):** Controls whether stopping Live capture saves a recording file path.
  - **`Output folder` (Text input):** Target directory for saved recordings.
  - **`Audio container` (Dropdown):** `WAV · 16 kHz Mono PCM`, `FLAC · Lossless Compressed`, `MP3 · 320 kbps`.
