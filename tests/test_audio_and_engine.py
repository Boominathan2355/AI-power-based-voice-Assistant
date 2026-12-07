"""Mocked unit tests for AudioRecorder, SpeakerPlayer, WhisperASR, KokoroTTS, and Engine."""

from __future__ import annotations

import queue
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import sounddevice as sd

from assistant.asr.whisper_asr import TARGET_SAMPLE_RATE, WhisperASR
from assistant.audio.player import SpeakerPlayer
from assistant.audio.recorder import FRAME_BYTES, SAMPLE_RATE, AudioRecorder
from assistant.core.engine import Engine
from assistant.nlu.matcher import CommandMatcher
from assistant.tts.kokoro_tts import KOKORO_SAMPLE_RATE, KokoroTTS


class _FakeRawInputStream:
    """Fake sd.RawInputStream feeding deterministic byte frames into the callback."""

    def __init__(self, frames: list[bytes], **kwargs: object) -> None:
        self._frames = list(frames)
        self._callback = kwargs.get("callback")

    def __enter__(self) -> _FakeRawInputStream:
        cb = self._callback
        if callable(cb):
            for frame in self._frames:
                cb(frame, len(frame) // 2, None, 0)
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _pcm_frame(amplitude: int) -> bytes:
    arr = np.full(FRAME_BYTES // 2, amplitude, dtype=np.int16)
    return arr.tobytes()


def test_recorder_no_mic_raises_runtime_error() -> None:
    """AudioRecorder raises descriptive RuntimeError when PortAudio fails."""
    recorder = AudioRecorder(vad_mode="energy")
    with (
        patch("sounddevice.RawInputStream", side_effect=sd.PortAudioError("no device")),
        pytest.raises(RuntimeError, match="Microphone capture failed"),
    ):
        recorder.capture_window(300)


def test_recorder_disconnect_timeout_raises_runtime_error() -> None:
    """AudioRecorder raises RuntimeError if input stream stalls/disconnects."""
    recorder = AudioRecorder(vad_mode="energy")
    with (
        patch("sounddevice.RawInputStream", side_effect=queue.Empty()),
        pytest.raises(RuntimeError, match="Microphone capture failed"),
    ):
        recorder.capture_window(300)


def test_recorder_silence_and_transient_spike_produce_empty_wav(tmp_path: Path) -> None:
    """Silence or a single-frame click does not trigger recording and writes 0 frames."""
    recorder = AudioRecorder(
        vad_mode="energy",
        silence_ms=120,
        max_record_s=1,
        energy_threshold=350.0,
        min_speech_frames=3,
        adaptive_vad=False,
    )
    silence = _pcm_frame(0)
    spike = _pcm_frame(4000)
    frames = [silence, silence, spike, silence, silence, silence] + [silence] * 30

    out_wav = tmp_path / "silent.wav"
    with patch(
        "sounddevice.RawInputStream",
        side_effect=lambda **kw: _FakeRawInputStream(frames, **kw),
    ):
        recorder.record_until_silence(out_wav)

    assert out_wav.exists()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnframes() == 0


def test_recorder_speech_with_preroll_and_trailing_silence(tmp_path: Path) -> None:
    """Sustained speech triggers recording with pre-roll and stops on trailing silence."""
    recorder = AudioRecorder(
        vad_mode="energy",
        silence_ms=90,
        max_record_s=2,
        energy_threshold=350.0,
        min_speech_frames=2,
        adaptive_vad=False,
    )
    silence = _pcm_frame(10)
    speech = _pcm_frame(2000)
    frames = [silence, silence, speech, speech, speech, silence, silence, silence, silence]

    out_wav = tmp_path / "cmd.wav"
    with patch(
        "sounddevice.RawInputStream",
        side_effect=lambda **kw: _FakeRawInputStream(frames, **kw),
    ):
        recorder.record_until_silence(out_wav)

    with wave.open(str(out_wav), "rb") as wf:
        # 2 pre_roll + 2 trigger + 1 speech + 3 silence = 8 frames (stop before 9th frame)
        assert wf.getnframes() > 0
        assert wf.getnframes() <= 8 * (FRAME_BYTES // 2)


def test_recorder_adaptive_noise_floor_rejects_steady_hum() -> None:
    """Adaptive VAD raises effective threshold when ambient floor rises gradually."""
    recorder = AudioRecorder(
        vad_mode="energy",
        energy_threshold=350.0,
        adaptive_vad=True,
    )
    hum = _pcm_frame(300)
    for _ in range(25):
        assert recorder._is_speech(hum) is False
    assert recorder._is_speech(_pcm_frame(2500)) is True


def test_recorder_stream_wake_windows_gates_silence() -> None:
    """stream_wake_windows skips silent windows and yields overlapping speech windows."""
    recorder = AudioRecorder(
        vad_mode="energy",
        energy_threshold=350.0,
        adaptive_vad=False,
    )
    silence = _pcm_frame(0)
    speech = _pcm_frame(2000)
    # 50 silent frames (~1.5s) then 15 speech frames
    frames = [silence] * 50 + [speech] * 15

    with patch(
        "sounddevice.RawInputStream",
        side_effect=lambda **kw: _FakeRawInputStream(frames, **kw),
    ):
        gen = recorder.stream_wake_windows(1500, step_ms=450)
        win = next(gen)
        assert win.dtype == np.int16
        assert win.size == 50 * (FRAME_BYTES // 2)


def test_speaker_player_empty_and_array() -> None:
    """SpeakerPlayer skips empty bytes and encodes arrays as 16-bit WAV."""

    class _FakePlatformPlayer:
        def __init__(self) -> None:
            self.played: list[bytes] = []

        def play_wav_bytes(self, wav_bytes: bytes) -> None:
            self.played.append(wav_bytes)

    plat = _FakePlatformPlayer()
    player = SpeakerPlayer(platform_player=plat)
    player.play_wav_bytes(b"")
    assert plat.played == []

    player.play_array(np.zeros(800, dtype=np.float32), 16000)
    assert len(plat.played) == 1
    assert plat.played[0][:4] == b"RIFF"


def test_whisper_asr_empty_resample_and_ffmpeg_fallback(tmp_path: Path) -> None:
    """WhisperASR handles empty audio, 48kHz stereo downsampling, and ffmpeg fallback."""

    class _FakeWhisperModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.calls = 0

        def transcribe(self, audio: object, **kwargs: object) -> tuple[list[object], object]:
            self.calls += 1
            if isinstance(audio, str) and self.calls == 1:
                raise TypeError("metadata_errors unsupported")
            return [SimpleNamespace(text="hello jarvis")], SimpleNamespace(language="en")

    with patch("assistant.asr.whisper_asr.WhisperModel", _FakeWhisperModel):
        asr = WhisperASR(model_size="tiny", beam_size=1, cpu_threads=1)

    assert asr.transcribe_array(np.zeros(0, dtype=np.int16)) == ("", "en")

    stereo_48k = np.ones((4800, 2), dtype=np.int16) * 1000
    prepared = asr._prepare_audio(stereo_48k, 48000)
    assert prepared.dtype == np.float32
    assert prepared.ndim == 1
    assert abs(prepared.size - 1600) <= 2

    dummy_file = tmp_path / "clip.m4a"
    dummy_file.write_bytes(b"fake")
    with (
        patch("shutil.which", return_value="ffmpeg"),
        patch.object(
            WhisperASR,
            "_decode_with_ffmpeg",
            return_value=np.ones(TARGET_SAMPLE_RATE, dtype=np.int16),
        ),
    ):
        text, lang = asr.transcribe_file(dummy_file, language_mode="thanglish")
    assert text == "hello jarvis"
    assert lang == "en"


def test_kokoro_tts_mocked_and_missing_dependency() -> None:
    """KokoroTTS handles voice normalization, caching, empty text, and ImportError."""
    fake_mod = types.ModuleType("kokoro")

    class _FakePipeline:
        def __init__(self, lang_code: str, device: str) -> None:
            self.calls: list[str] = []

        def __call__(self, text: str, voice: str) -> list[tuple[str, str, np.ndarray]]:
            self.calls.append(voice)
            return [("g", "p", np.ones(240, dtype=np.float32) * 0.1)]

    fake_mod.KPipeline = _FakePipeline  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"kokoro": fake_mod}),
        patch("assistant.tts.kokoro_tts.configure_cpu_threads"),
    ):
        tts = KokoroTTS(lang_code="b", cpu_threads=1, voice="bf_emma")
        assert tts.synthesize_wav_bytes("   ") == b""
        wav1 = tts.synthesize_wav_bytes("Hello", voice="Male")
        wav2 = tts.synthesize_wav_bytes("Hello", voice="male")
        assert wav1[:4] == b"RIFF"
        assert wav1 == wav2
        assert tts._pipeline.calls == ["bm_george"]
        samples, sr = tts.synthesize("Hi")
        assert sr == KOKORO_SAMPLE_RATE
        assert samples.size == 240

    with (
        patch.dict(sys.modules, {"kokoro": None}),
        patch("assistant.tts.kokoro_tts.configure_cpu_threads"),
        pytest.raises(RuntimeError, match="Python 3.11"),
    ):
        KokoroTTS()


def test_engine_skips_silent_turn_and_backs_off_on_errors(tmp_path: Path) -> None:
    """Engine skips ASR on empty WAV, executes normal turns, and exits on KeyboardInterrupt."""

    class _Recorder:
        def __init__(self, empty: bool) -> None:
            self.empty = empty

        def record_until_silence(self, out_path: Path) -> Path:
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"" if self.empty else _pcm_frame(1000))
            return out_path

    class _ASR:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_file(self, path: Path) -> tuple[str, str]:
            self.calls += 1
            return "hello", "en"

    class _TTS:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        def synthesize_wav_bytes(self, text: str) -> bytes:
            self.spoken.append(text)
            return b"RIFF"

    class _Player:
        def play_wav_bytes(self, wav_bytes: bytes) -> None:
            _ = wav_bytes

    class _Wake:
        def __init__(self, fail_once: bool = False) -> None:
            self.calls = 0
            self.fail_once = fail_once

        def wait_for_wake(self) -> bool:
            self.calls += 1
            if self.fail_once and self.calls == 1:
                raise RuntimeError("mic unplugged")
            if self.calls >= 3:
                raise KeyboardInterrupt()
            return True

    asr_silent = _ASR()
    tts_silent = _TTS()
    eng_silent = Engine(
        recorder=_Recorder(empty=True),
        asr=asr_silent,
        tts=tts_silent,
        matcher=CommandMatcher([]),
        wake_detector=_Wake(),  # type: ignore[arg-type]
        player=_Player(),  # type: ignore[arg-type]
    )
    eng_silent.run_once()
    assert asr_silent.calls == 0
    assert tts_silent.spoken == ["Yes?"]

    asr_err = _ASR()
    tts_err = _TTS()
    eng_loop = Engine(
        recorder=_Recorder(empty=False),
        asr=asr_err,
        tts=tts_err,
        matcher=CommandMatcher([]),
        wake_detector=_Wake(fail_once=True),  # type: ignore[arg-type]
        player=_Player(),  # type: ignore[arg-type]
    )
    with patch("time.sleep") as mock_sleep:
        eng_loop.run_forever()
    mock_sleep.assert_called_once()
    assert "Goodbye" in tts_err.spoken


def test_engine_turn_outcome_empty_transcript_corrupt_wav_stop_and_audit(tmp_path: Path) -> None:
    """Engine returns TurnOutcome, guards empty/corrupt audio, supports stop(), and logs audit."""
    import threading

    from assistant.nlu.matcher import Command
    from assistant.storage.db import AssistantDB

    class _Recorder:
        def __init__(self, mode: str = "valid") -> None:
            self.mode = mode

        def record_until_silence(self, out_path: Path) -> Path:
            if self.mode == "corrupt":
                out_path.write_bytes(b"not-a-wav-file" * 10)
                return out_path
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(_pcm_frame(1000))
            return out_path

    class _LangASR:
        def __init__(self, text: str) -> None:
            self.text = text
            self.seen_modes: list[str] = []

        def transcribe_file(
            self,
            path: Path,
            *,
            language_mode: str = "auto",
        ) -> tuple[str, str]:
            _ = path
            self.seen_modes.append(language_mode)
            return self.text, "ta"

    class _FailingTTS:
        def synthesize_wav_bytes(self, text: str) -> bytes:
            raise RuntimeError(f"TTS down for {text}")

    class _WakeOnce:
        def wait_for_wake(self) -> bool:
            return True

    class _Player:
        def play_wav_bytes(self, wav_bytes: bytes) -> None:
            _ = wav_bytes

    # Invalid language_mode fails fast.
    with pytest.raises(ValueError, match="Unsupported language_mode"):
        Engine(
            recorder=_Recorder(),
            asr=_LangASR("hi"),
            tts=_FailingTTS(),
            matcher=CommandMatcher([]),
            wake_detector=_WakeOnce(),  # type: ignore[arg-type]
            language_mode="french",
        )

    # Corrupt WAV is rejected cleanly before ASR.
    corrupt_wav = tmp_path / "bad.wav"
    corrupt_wav.write_bytes(b"X" * 100)
    assert Engine._wav_has_audio(corrupt_wav) is False
    assert Engine._wav_has_audio(tmp_path / "missing.wav") is False

    # Empty transcript uses localized thanglish fallback and avoids router.
    spoken_empty: list[str] = []

    class _CaptureTTS:
        def synthesize_wav_bytes(self, text: str) -> bytes:
            spoken_empty.append(text)
            return b"RIFF"

    eng_empty = Engine(
        recorder=_Recorder(),
        asr=_LangASR("   "),
        tts=_CaptureTTS(),
        matcher=CommandMatcher([]),
        wake_detector=_WakeOnce(),  # type: ignore[arg-type]
        player=_Player(),  # type: ignore[arg-type]
        language_mode="thanglish",
    )
    empty_outcome = eng_empty.run_once()
    assert empty_outcome is not None
    assert empty_outcome.command == "empty"
    assert spoken_empty == ["Sollunga", "Puriyala"]

    # Classifier errors fall back to matcher, TTS failure still logs audit + outcome, stop() exits.
    db = AssistantDB(":memory:")
    asr_ok = _LangASR("hello")
    stop_ev = threading.Event()
    matcher = CommandMatcher(
        [Command(name="greet", patterns=[], handler=lambda _t: "Hi there")]
    )
    # Use a simple pattern that matches "hello".
    import re

    matcher = CommandMatcher(
        [Command(name="greet", patterns=(re.compile(r"hello"),), handler=lambda _t: "Hi there")]
    )
    eng = Engine(
        recorder=_Recorder(),
        asr=asr_ok,
        tts=_FailingTTS(),
        matcher=matcher,
        wake_detector=_WakeOnce(),  # type: ignore[arg-type]
        player=_Player(),  # type: ignore[arg-type]
        classifier=lambda _t: (_ for _ in ()).throw(RuntimeError("classifier broke")),
        db=db,
        language_mode="english",
        stop_event=stop_ev,
    )
    outcome = eng.run_once()
    assert outcome is not None
    assert outcome.command == "greet"
    assert outcome.reply == "Hi there"
    assert asr_ok.seen_modes == ["english"]
    audits = db.list_audit_logs(category="turn")
    assert len(audits) == 1
    assert "cmd=greet" in audits[0]["detail"]

    eng.stop()
    assert eng.run_once() is None


def test_kokoro_tts_pipeline_factory_truncation_gender_and_settings_validation() -> None:
    """KokoroTTS resolves gender in synthesize(), caps length, and Settings validates safely."""
    from assistant.config import Settings
    from assistant.tts.kokoro_tts import resolve_voice_id

    seen_calls: list[tuple[str, str]] = []

    class _CustomPipeline:
        sample_rate = 22050

        def __call__(self, text: str, voice: str) -> list[tuple[str, str, np.ndarray]]:
            seen_calls.append((text, voice))
            return [("g", "p", np.ones(120, dtype=np.float32) * 0.2)]

    with patch("assistant.tts.kokoro_tts.configure_cpu_threads"):
        tts = KokoroTTS(
            lang_code="b",
            voice="bf_emma",
            pipeline_factory=lambda _lang: _CustomPipeline(),
        )
        # Empty text returns empty array cleanly without calling pipeline.
        empty_arr, sr0 = tts.synthesize("   ")
        assert empty_arr.size == 0
        assert sr0 == 22050
        assert seen_calls == []

        # Gender resolution works in synthesize() directly, and long text truncates cleanly.
        long_text = "word " * 200
        samples, sr = tts.synthesize(long_text, voice="male")
        assert sr == 22050
        assert samples.size == 120
        assert seen_calls[0][1] == "bm_george"
        assert len(seen_calls[0][0]) <= 600

        # Cache hit + clear_cache + close work cleanly.
        wav1 = tts.synthesize_wav_bytes("Hi")
        wav2 = tts.synthesize_wav_bytes("Hi")
        assert wav1 == wav2
        tts.clear_cache()
        tts.close()

    assert resolve_voice_id("a", "female", "bf_emma") == "af_heart"
    assert resolve_voice_id("x", "male", "custom_v") == "custom_v"

    # Settings validation checks: dedup wake_words, opt-out name, CORS shape, api_allow_insecure.
    s_dedup = Settings(_env_file=None, name="Jarvis", wake_words="jarvis,jarvis")
    assert s_dedup.wake_words == ("jarvis",)

    s_optout = Settings(
        _env_file=None,
        name="Jarvis",
        wake_words="computer",
        wake_words_include_name=False,
    )
    assert s_optout.wake_words == ("computer",)

    with pytest.raises(ValueError, match="Invalid CORS origin"):
        Settings(_env_file=None, cors_origins="htp://bad-origin")

    with pytest.raises(ValueError, match="api_allow_insecure"):
        Settings(_env_file=None, api_host="0.0.0.0", api_key=None, api_allow_insecure=True)
