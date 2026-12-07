"""Application entry point.

Subcommands:

* ``ai-transcriber``                     open the desktop window
* ``ai-transcriber --check``             validate configuration and report providers
* ``ai-transcriber --devices``           list microphones and loopback devices
* ``ai-transcriber --transcribe FILE``   headless file transcription
* ``ai-transcriber --live``              headless live transcription to stdout
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .core.config import CaptureSource, Settings, TranscriptionMode, load_settings
from .core.exceptions import AITranscriberError, ConfigurationError
from .core.logging import configure_logging
from .export.exporters import ExportFormat, export_transcript


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-transcriber",
        description="Record or import audio and transcribe it with local or cloud engines.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate configuration, create data folders, print settings, then exit",
    )
    parser.add_argument("--devices", action="store_true", help="list capture devices and exit")
    parser.add_argument(
        "--transcribe",
        metavar="FILE",
        help="transcribe an audio file without opening the window",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "local", "cloud"],
        default="auto",
        help="engine for --transcribe (cloud also enables consent for this run)",
    )
    parser.add_argument(
        "--format",
        dest="export_format",
        choices=[fmt.value for fmt in ExportFormat],
        help="also write the transcript in this format",
    )
    parser.add_argument("--output", metavar="PATH", help="output path for --format")
    parser.add_argument("--language", help="language hint (ISO code such as en or fil)")
    parser.add_argument(
        "--live",
        action="store_true",
        help="transcribe microphone or system audio to stdout until Ctrl+C",
    )
    parser.add_argument(
        "--source",
        choices=["microphone", "system"],
        default="microphone",
        help="capture source for --live",
    )
    parser.add_argument(
        "--seconds", type=float, default=0.0, help="stop --live after this many seconds"
    )
    parser.add_argument(
        "--type",
        action="store_true",
        help="with --live, type the text into the focused window",
    )
    return parser


def _report(settings: Settings) -> int:
    from .services import ApplicationServices

    directories = settings.ensure_dirs()
    cloud = "configured" if settings.cloud_configured else "not configured"
    llm = "configured" if settings.llm_configured else "not configured"

    print(f"{settings.app_name} {__version__} - configuration OK")
    for directory in directories:
        print(f"  folder         : {directory}")
    print(
        f"  transcription  : {settings.transcription_mode.value} "
        f"(model={settings.local_model_size.value}, device={settings.local_device.value})"
    )
    print(f"  cloud          : {cloud} -> {settings.freellmapi_base_url}")
    print(f"  cleanup        : {settings.cleanup_mode.value} (LLM {llm})")
    print(f"  retention      : {settings.retention.value}")
    print(f"  log file       : {settings.log_file if settings.log_to_file else 'disabled'}")

    services = ApplicationServices.build(settings)
    try:
        print("\nProviders:")
        for name, (ready, detail) in services.manager.provider_status().items():
            print(f"  {'OK ' if ready else 'NO '} {name}: {detail}")
        total = services.history.count()
        print(f"\nHistory        : {total} transcript(s) in {settings.history_db_path}")
    finally:
        services.close()

    from .audio.backends import list_loopbacks, list_microphones

    microphones = list_microphones()
    loopbacks = list_loopbacks()
    print(f"\nMicrophones    : {len(microphones)}")
    for device in microphones:
        print(f"  - {device}")
    print(f"System audio   : {len(loopbacks)}")
    for device in loopbacks:
        print(f"  - {device}")

    warnings = settings.startup_warnings()
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


def _device_report() -> int:
    from .audio.backends import list_loopbacks, list_microphones

    print("Microphones (sounddevice):")
    microphones = list_microphones()
    for device in microphones:
        print(f"  [{device.id}] {device}")
    if not microphones:
        print("  (none)")

    print("\nSystem audio / loopback (SoundCard):")
    loopbacks = list_loopbacks()
    for device in loopbacks:
        print(f"  {device.name}")
    if not loopbacks:
        print("  (none)")
    return 0


def _settings_for_run(settings: Settings, engine: str) -> Settings:
    if engine == "local":
        return settings.model_copy(update={"transcription_mode": TranscriptionMode.LOCAL})
    if engine == "cloud":
        # Selecting the cloud engine on the command line is an explicit request to
        # upload this file, so consent is granted for this run only.
        return settings.model_copy(
            update={"transcription_mode": TranscriptionMode.CLOUD, "cloud_consent": True}
        )
    return settings


def _transcribe(settings: Settings, path: Path, arguments: argparse.Namespace) -> int:
    from .services import ApplicationServices

    settings = _settings_for_run(settings, arguments.engine)
    services = ApplicationServices.build(settings)
    started = time.perf_counter()
    try:
        job = services.manager.transcribe_file(path, language=arguments.language)
    except AITranscriberError as exc:
        print(f"Error: {exc.user_message}", file=sys.stderr)
        services.close()
        return 1
    except Exception as exc:  # noqa: BLE001 - keep the CLI from dumping a traceback
        print(f"Error: {exc}", file=sys.stderr)
        services.close()
        return 1

    elapsed = time.perf_counter() - started
    print(job.result.text or "(no speech detected)")
    print(
        f"\n--- {job.provider} | {job.result.model or 'n/a'} | "
        f"{len(job.result.text)} chars | {elapsed:.1f}s ---",
        file=sys.stderr,
    )
    for warning in job.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    transcript_id = services.save_result(
        job.result, source="file", audio_path=path, title=path.stem
    )
    print(f"saved transcript #{transcript_id}", file=sys.stderr)

    if arguments.export_format:
        fmt = ExportFormat(arguments.export_format)
        target = (
            Path(arguments.output)
            if arguments.output
            else settings.transcripts_path / f"{path.stem}.{fmt.value}"
        )
        export_transcript(job.result, target, fmt=fmt, title=path.stem)
        print(f"exported {target}", file=sys.stderr)

    services.close()
    return 0


def _live(settings: Settings, arguments: argparse.Namespace) -> int:
    from .live.session import LiveEvent, LiveSession
    from .services import ApplicationServices

    source = CaptureSource.SYSTEM if arguments.source == "system" else CaptureSource.MICROPHONE
    settings = settings.model_copy(update={"capture_source": source})
    services = ApplicationServices.build(settings)

    sink = None
    if arguments.type:
        from .output.typewriter import typing_sink

        sink = typing_sink(char_delay_ms=settings.auto_type_char_delay_ms)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    recording = settings.recordings_path / f"live-{source.value}-{stamp}.wav"

    def on_event(event: LiveEvent) -> None:
        if event.kind == "transcript":
            print(event.text, flush=True)
        elif event.kind == "warning":
            print(f"warning: {event.detail}", file=sys.stderr, flush=True)
        elif event.kind == "error":
            print(f"error: {event.detail}", file=sys.stderr, flush=True)
        elif event.kind == "started":
            print(f"# live: {event.provider} · {event.detail}", file=sys.stderr, flush=True)

    session = LiveSession(
        settings,
        services.manager,
        on_event=on_event,
        sink=sink,
        recording_path=recording,
        language=arguments.language,
    )
    try:
        session.start()
    except AITranscriberError as exc:
        print(f"Error: {exc.user_message}", file=sys.stderr)
        services.close()
        return 1

    print(
        f"# recording to {recording}\n# press Ctrl+C to stop",
        file=sys.stderr,
        flush=True,
    )
    deadline = time.monotonic() + arguments.seconds if arguments.seconds > 0 else None
    try:
        while session.state.value in {"running", "paused"}:
            time.sleep(0.2)
            if deadline is not None and time.monotonic() >= deadline:
                break
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        services.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the application. Returns a process exit code."""
    arguments = _build_parser().parse_args(argv)

    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    logger = configure_logging(settings)
    logger.info("Starting %s %s", settings.app_name, __version__)
    for warning in settings.startup_warnings():
        logger.warning(warning)

    if arguments.devices:
        return _device_report()
    if arguments.check:
        return _report(settings)
    if arguments.transcribe:
        return _transcribe(settings, Path(arguments.transcribe), arguments)
    if arguments.live:
        return _live(settings, arguments)

    from .ui.app import run_ui  # imported late so --check works without a display

    try:
        return run_ui(settings)
    except Exception:
        logger.exception("Unhandled error, shutting down")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
