"""Application entry point for the CPU-only voice assistant."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import psutil
import structlog

from assistant.asr.whisper_asr import get_asr
from assistant.audio.player import SpeakerPlayer
from assistant.audio.recorder import AudioRecorder
from assistant.brain.llm_brain import get_brain
from assistant.config import Settings
from assistant.core.engine import Engine
from assistant.logging_setup import configure_logging
from assistant.nlu.matcher import Command, CommandMatcher, load_command_patterns
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter
from assistant.tools.app_tool import ChromeTool, EditorTool
from assistant.tools.base import Tool
from assistant.tools.ocr_tool import OcrScreenTool
from assistant.tools.system_tool import SystemTool
from assistant.tools.time_tool import DateTool, TimeTool
from assistant.tts.kokoro_tts import configure_cpu_threads, get_tts
from assistant.wake.detector import WakeWordDetector

logger = structlog.get_logger(__name__)

_DEFAULT_PATTERNS: dict[str, tuple[str, ...]] = {
    "time": (
        r"(?:\b(?:what(?:'s|\s+is)?\s+(?:the\s+)?time|current\s+time|tell\s+(?:me\s+)?(?:the\s+)?time|time\s+tell|neram)\b|^\s*time\s*$|(?:^|(?<=\s))மணி(?=\s|$|[.,!?;:]))",
    ),
    "date": (
        r"(?:\b(?:today(?:'s)?\s+date|today\s+date|what(?:'s|\s+is)?\s+(?:the\s+)?date|current\s+date|thedi)\b|^\s*(?:date|today)\s*$|(?:^|(?<=\s))தேதி(?=\s|$|[.,!?;:]))",
    ),
    "open_chrome": (
        r"(?:\bopen\s+(?:google\s+)?chrome\b|^\s*chrome\s*$|(?:^|(?<=\s))குரோம்(?=\s|$|[.,!?;:]))",
    ),
    "open_editor": (
        r"\b(?:open\s+(?:notepad|text\s+editor|editor)|launch\s+(?:notepad|editor))\b|^\s*notepad\s*$",
    ),
    "system_status": (
        r"\b(?:system\s+status|check\s+(?:system|cpu|ram)|(?:cpu|ram|disk|battery)\s+(?:usage|status))\b|^\s*(?:system\s+status|status)\s*$",
    ),
    "ocr_screen": (
        r"\b(?:read\s+(?:the\s+)?screen|screen\s+text|what.?s\s+on\s+(?:the\s+)?screen)\b",
    ),
}


def build_matcher(settings: Settings, commands_yaml: Path | None = None) -> CommandMatcher:
    """Build the rule-based CommandMatcher with built-in tools and YAML patterns."""
    yaml_path = commands_yaml or Path("config/commands.yaml")
    loaded = load_command_patterns(yaml_path)

    tools: dict[str, Tool] = {
        "time": TimeTool(),
        "date": DateTool(),
        "open_chrome": ChromeTool(),
        "open_editor": EditorTool(),
        "system_status": SystemTool(),
        "ocr_screen": OcrScreenTool(tesseract_cmd=settings.tesseract_cmd),
    }

    commands: list[Command] = []
    for name, tool in tools.items():
        raw_patterns = loaded.get(name, _DEFAULT_PATTERNS[name])
        compiled = tuple(re.compile(pat, re.IGNORECASE) for pat in raw_patterns)
        commands.append(Command(name=name, patterns=compiled, handler=tool.run))

    return CommandMatcher(commands)


def run_check(settings: Settings) -> int:
    """Verify CPU models, microphone capture, and TTS synthesis, then exit 0/1."""
    report: dict[str, object] = {
        "status": "ok",
        "asr_model": settings.asr_model,
        "cpu_threads": settings.cpu_threads,
        "vad_mode": settings.vad_mode,
        "checks": {},
    }
    checks: dict[str, str] = {}
    failed = False

    try:
        get_asr(
            model_size=settings.asr_model,
            beam_size=settings.asr_beam_size,
            cpu_threads=settings.cpu_threads,
        )
        checks["asr"] = "ok"
    except Exception as exc:
        checks["asr"] = f"error: {exc}"
        failed = True

    try:
        tts = get_tts(
            lang_code=settings.tts_lang,
            cpu_threads=settings.cpu_threads,
            voice=settings.tts_voice,
        )
        wav = tts.synthesize_wav_bytes("Ready")
        checks["tts"] = "ok" if wav else "error: empty synthesis"
        if not wav:
            failed = True
    except Exception as exc:
        checks["tts"] = f"error: {exc}"
        failed = True

    try:
        vad_mode: Literal["webrtc", "energy"] = (
            "webrtc" if settings.vad_mode == "webrtc" else "energy"
        )
        recorder = AudioRecorder(
            vad_mode=vad_mode,
            vad_aggressiveness=settings.vad_aggressiveness,
            silence_ms=settings.silence_ms,
            max_record_s=settings.max_record_s,
        )
        samples = recorder.capture_window(300)
        checks["microphone"] = "ok" if samples.size > 0 else "error: no samples captured"
        if samples.size == 0:
            failed = True
    except Exception as exc:
        checks["microphone"] = f"error: {exc}"
        failed = True

    try:
        SpeakerPlayer()
        checks["speaker"] = "ok"
    except Exception as exc:
        checks["speaker"] = f"error: {exc}"
        failed = True

    report["checks"] = checks
    if failed:
        report["status"] = "failed"
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Initialize CPU models, announce readiness, and run the voice loop."""
    parser = argparse.ArgumentParser(description="CPU-only voice-first assistant")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load models, verify microphone and speaker, print JSON report, and exit.",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    configure_logging(settings.log_level)
    configure_cpu_threads(settings.cpu_threads)

    if args.check:
        return run_check(settings)

    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    logger.info(
        "assistant_starting",
        platform=sys.platform,
        cpu_count=os.cpu_count(),
        cpu_threads=settings.cpu_threads,
        ram_gb=ram_gb,
        asr_model=settings.asr_model,
        vad_mode=settings.vad_mode,
        wake_words=settings.wake_words,
    )

    t_asr = time.perf_counter()
    asr = get_asr(
        model_size=settings.asr_model,
        beam_size=settings.asr_beam_size,
        cpu_threads=settings.cpu_threads,
    )
    logger.info("asr_loaded", elapsed_ms=round((time.perf_counter() - t_asr) * 1000.0, 1))

    t_tts = time.perf_counter()
    tts = get_tts(
        lang_code=settings.tts_lang,
        cpu_threads=settings.cpu_threads,
        voice=settings.tts_voice,
    )
    logger.info("tts_loaded", elapsed_ms=round((time.perf_counter() - t_tts) * 1000.0, 1))

    vad_mode: Literal["webrtc", "energy"] = (
        "webrtc" if settings.vad_mode == "webrtc" else "energy"
    )
    recorder = AudioRecorder(
        vad_mode=vad_mode,
        vad_aggressiveness=settings.vad_aggressiveness,
        silence_ms=settings.silence_ms,
        max_record_s=settings.max_record_s,
    )
    player = SpeakerPlayer()
    matcher = build_matcher(settings)
    wake_detector = WakeWordDetector(
        asr=asr,
        wake_words=settings.wake_words,
        window_ms=settings.wake_window_ms,
        recorder=recorder,
    )

    db = AssistantDB(settings.db_path)
    router = ActionRouter(
        matcher,
        db=db,
        brain=get_brain(settings),
        memory_turns=settings.llm_memory_turns,
        music_dir=settings.music_dir,
    )
    engine = Engine(
        recorder=recorder,
        asr=asr,
        tts=tts,
        matcher=matcher,
        wake_detector=wake_detector,
        player=player,
        db=db,
        router=router,
        language_mode=settings.language_mode,
    )

    try:
        engine.speak("Assistant ready")
        engine.run_forever()
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
