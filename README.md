# CPU-Only Voice-First Assistant

A production-grade, cross-platform, fully local, **CPU-only**, **voice-first** assistant with **no LLM** (rule-based regex + Thanglish/Tamil normalization). Interaction is 100% voice-driven (microphone in, speaker out); the terminal is used strictly for `structlog` diagnostics.

## Architecture Highlights

- **No LLM / No GPU**: Uses `faster-whisper` (`device="cpu"`, `compute_type="int8"`) and `kokoro` (`device="cpu"`) with pinned CPU threads (`max(1, cpu_count // 2)`).
- **Single-Model Wake Word**: Reuses the same `WhisperModel` singleton on short rolling windows (default `1500 ms`) to detect wake phrases (`assistant`, `hey assistant`).
- **Voice-First UX**:
  1. Announces `"Assistant ready"` once models are loaded.
  2. Listens for wake phrase -> speaks `"Yes?"`.
  3. Records command until trailing silence (WebRTC VAD on Unix, energy VAD on Windows).
  4. Matches command via regex + Thanglish normalizer -> speaks short reply.
- **Platform Abstraction Layer**: `AudioPlayer`, `AppLauncher`, `ScreenGrabber`, and `Paths` dispatched via `sys.platform` for Linux (including Raspberry Pi 5), Windows 10/11, and macOS.

---

## Installation

### 1. Create a Python 3.11+ virtual environment

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```

### 2. Install CPU-Only PyTorch FIRST

Do **not** install CUDA, `torchvision`, or `torchaudio`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install the Assistant

```bash
pip install -e ".[dev]"
```

### 4. OS-Specific Dependencies & Permissions

#### Linux (Ubuntu / Debian / Raspberry Pi 5)
```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev libsndfile1 pulseaudio-utils alsa-utils tesseract-ocr espeak-ng
```
- **Microphone**: Ensure your user is in the `audio` group (`sudo usermod -aG audio $USER`).
- **Raspberry Pi 5**: Use `ASSISTANT_ASR_MODEL=tiny` and `ASSISTANT_CPU_THREADS=2`.

#### Windows 10 / 11
- Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (auto-detected at `C:\Program Files\Tesseract-OCR\tesseract.exe`).
- **Microphone**: Enable **Settings -> Privacy & security -> Microphone -> Let desktop apps access your microphone**.
- VAD automatically defaults to `"energy"` (`webrtcvad` C++ build tools are not required on Windows).

#### macOS
```bash
brew install portaudio libsndfile tesseract espeak-ng
```
- **Microphone & Screen Recording**: Grant your terminal app access in **System Settings -> Privacy & Security -> Microphone** and **Screen Recording** (for `ocr_screen`).

---

## Configuration

Copy `.env.example` to `.env` and customize as needed:

```bash
cp .env.example .env
```

Key wake-word settings:
- `ASSISTANT_WAKE_WORDS=assistant,hey assistant` (comma-separated, case-insensitive)
- `ASSISTANT_WAKE_WINDOW_MS=1500` (rolling window duration in ms)
- `ASSISTANT_ASR_MODEL=tiny` (`tiny`, `base`, or `small` allowed)

---

## Running

Start the voice assistant (no terminal input; speak into your microphone):

```bash
assistant
```

Optional live transcript WebSocket viewer (run in a second terminal):

```bash
assistant-ws
# Open http://127.0.0.1:8765
```

---

## Expected Latencies (Dual-Core i7, 12 GB RAM, CPU-Only)

| Stage | Typical Latency (`tiny`, `int8`) |
| --- | --- |
| Startup (Whisper `tiny` + Kokoro load) | ~2.5 – 5.0 s |
| Wake-word window ASR (`1.5 s` audio) | ~180 – 350 ms |
| Command ASR (`2–3 s` utterance) | ~250 – 500 ms |
| Rule-based NLU match | < 1 ms |
| Kokoro TTS (short phrase, `< 15` words) | ~200 – 450 ms |

---

## Running Tests

Tests mock ASR, TTS, audio hardware, and Tesseract, and run without a microphone or downloaded models:

```bash
pytest
ruff check src tests
mypy src
```
