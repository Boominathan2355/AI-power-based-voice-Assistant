# Hosting Specification: CPU-Only Voice-First Assistant

## 1. Supported Host Platforms

| OS | Version | Architecture | Min CPU | Min RAM | Free Disk | Audio Requirements | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ubuntu | 22.04 LTS / 24.04 LTS | x86_64, arm64 | 2 cores (AVX2 recommended) | 4 GB | 2 GB | ALSA + PipeWire or PulseAudio | Primary reference Linux target |
| Debian | 12 (Bookworm) | x86_64, arm64 | 2 cores | 4 GB | 2 GB | ALSA + PipeWire or PulseAudio | Requires `portaudio19-dev` |
| Fedora | 40 | x86_64, arm64 | 2 cores | 4 GB | 2 GB | ALSA + PipeWire (`pipewire-alsa`) | Uses `dnf` and `firewalld` |
| Windows | 10 (21H2+) / 11 | x86_64 | 2 cores | 4 GB | 2 GB | WASAPI / MME mic & speaker | `vad_mode` defaults to `energy` |
| macOS | 13 (Ventura)+ | arm64 (Apple Silicon), x86_64 | 2 cores | 4 GB | 2 GB | CoreAudio mic & speaker | Requires Microphone + Screen Recording TCC grants |
| Raspberry Pi OS | 64-bit (Bookworm) | arm64 (aarch64) | Pi 4 (4-core) / Pi 5 (4-core) | 4 GB (8 GB Pi 5 rec.) | 4 GB | USB mic or I2S HAT + 3.5 mm/HDMI/USB speaker | Pin `ASSISTANT_CPU_THREADS=2` to limit heat |

### CPU-Only Latency Expectations

Measured per 3-second command utterance (ASR) and per short reply sentence under 15 words (Kokoro TTS):

| Platform (Representative CPU) | ASR `tiny` (`int8`, 3 s audio) | ASR `small` (`int8`, 3 s audio) | Kokoro TTS (1 short sentence) |
| --- | --- | --- | --- |
| Linux x86_64 (Dual-Core i7, 12 GB RAM) | 250–450 ms | 900–1600 ms | 200–450 ms |
| Linux x86_64 (4-Core i5/Ryzen 5) | 150–300 ms | 550–950 ms | 120–280 ms |
| Windows 11 x86_64 (Dual/Quad-Core) | 280–500 ms | 950–1700 ms | 220–480 ms |
| macOS 14 arm64 (Apple M1/M2 CPU-only) | 120–240 ms | 420–750 ms | 110–220 ms |
| Raspberry Pi 5 (ARM Cortex-A76, 8 GB) | 400–800 ms | 1800–3200 ms | 450–900 ms |
| Raspberry Pi 4 (ARM Cortex-A72, 4 GB) | 850–1400 ms | 3500–6000 ms | 900–1600 ms |

---

## 2. Hardware Sizing

- **Minimum**: 2-core CPU, 4 GB RAM, 2 GB free disk, working microphone and speaker.
- **Recommended**: 4-core CPU, 8 GB RAM, 5 GB free disk.
- **Raspberry Pi 5**: 8 GB RAM variant recommended to avoid swap pressure when both `faster-whisper` and `kokoro` are resident in memory.
- **CPU Thread Allocation**: `ASSISTANT_CPU_THREADS` defaults to `0`, which resolves at startup to `max(1, cpu_count // 2)`. This prevents `torch`, OpenMP, and MKL thread oversubscription from starving the audio capture callback thread.

| Platform | Idle RAM (Models Loaded) | Peak RAM (During Turn) | Disk Footprint (Code + Venv + Models) |
| --- | --- | --- | --- |
| Linux (x86_64) | 750–950 MB | 1.1–1.4 GB | ~1.2 GB |
| Windows 10/11 | 850–1100 MB | 1.2–1.6 GB | ~1.3 GB |
| macOS 13+ | 800–1050 MB | 1.2–1.5 GB | ~1.2 GB |
| Raspberry Pi OS 64-bit | 700–900 MB | 1.1–1.4 GB | ~1.2 GB |

---

## 3. Prerequisites (per OS)

### Ubuntu 22.04/24.04, Debian 12, and Raspberry Pi OS 64-bit

```bash
sudo apt-get update
sudo apt-get install -y \
  python3.11 python3.11-venv python3.11-dev \
  build-essential git curl \
  libportaudio2 portaudio19-dev libsndfile1 ffmpeg \
  pulseaudio-utils alsa-utils \
  tesseract-ocr tesseract-ocr-eng espeak-ng
```

### Fedora 40

```bash
sudo dnf install -y \
  python3.11 python3.11-devel \
  gcc gcc-c++ make git curl \
  portaudio portaudio-devel libsndfile ffmpeg \
  pipewire-utils alsa-utils \
  tesseract tesseract-langpack-eng espeak-ng
```

### Windows 10 / 11 (PowerShell as Administrator)

Note: `sounddevice` bundles PortAudio in its Windows wheel. Install Python 3.11, FFmpeg, Tesseract, and C++ Build Tools (only needed if compiling optional native wheels):

```powershell
winget install --id Python.Python.3.11 -e --source winget
winget install --id Gyan.FFmpeg -e --source winget
winget install --id UB-Mannheim.TesseractOCR -e --source winget
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --source winget --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools"
```

### macOS 13+ (zsh)

```zsh
xcode-select --install
brew install python@3.11 portaudio libsndfile ffmpeg tesseract espeak-ng
```

### CPU-Only PyTorch Installation (All Platforms)

Always install the CPU-only `torch` wheel **before** installing `voice-assistant` so `pip` does not pull CUDA packages:

```bash
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 4. Installation Steps

### Linux (Ubuntu / Debian / Fedora / Raspberry Pi OS)

```bash
# 1. Create dedicated non-login service user
sudo useradd --system --create-home --home-dir /var/lib/voice-assistant \
  --shell /usr/sbin/nologin --groups audio voiceassist

# 2. Create directories
sudo mkdir -p /opt/voice-assistant /etc/voice-assistant \
  /var/lib/voice-assistant /var/cache/voice-assistant /var/log/voice-assistant

# 3. Clone or copy repository into /opt/voice-assistant
sudo git clone https://example.org/voice-assistant.git /opt/voice-assistant
cd /opt/voice-assistant

# 4. Create virtual environment and install CPU-only torch + package
sudo python3.11 -m venv /opt/voice-assistant/.venv
sudo /opt/voice-assistant/.venv/bin/pip install --upgrade pip
sudo /opt/voice-assistant/.venv/bin/pip install --no-cache-dir torch \
  --index-url https://download.pytorch.org/whl/cpu
sudo /opt/voice-assistant/.venv/bin/pip install -e ".[dev,linux]"

# 5. Configure environment and shared model cache
sudo cp /opt/voice-assistant/.env.example /etc/voice-assistant/.env
sudo ln -sf /etc/voice-assistant/.env /opt/voice-assistant/.env
sudo chown -R root:voiceassist /opt/voice-assistant
sudo chmod -R a+rX /opt/voice-assistant
sudo chown -R voiceassist:voiceassist /var/lib/voice-assistant /var/cache/voice-assistant /var/log/voice-assistant
sudo chown root:voiceassist /etc/voice-assistant/.env
sudo chmod 0600 /etc/voice-assistant/.env
```

Set shared cache environment variables for Linux in `/etc/voice-assistant/.env` or the systemd unit:

```bash
HF_HOME=/var/cache/voice-assistant/huggingface
XDG_CACHE_HOME=/var/cache/voice-assistant
```

### Windows 10 / 11 (PowerShell as Administrator)

```powershell
# 1. Create application and cache directories
New-Item -ItemType Directory -Force -Path C:\VoiceAssistant, C:\VoiceAssistant\cache, C:\VoiceAssistant\logs

# 2. Copy or clone repository into C:\VoiceAssistant
git clone https://example.org/voice-assistant.git C:\VoiceAssistant\app
Set-Location C:\VoiceAssistant\app

# 3. Create virtual environment and install CPU-only torch + package
py -3.11 -m venv C:\VoiceAssistant\.venv
C:\VoiceAssistant\.venv\Scripts\python.exe -m pip install --upgrade pip
C:\VoiceAssistant\.venv\Scripts\pip.exe install --no-cache-dir torch `
  --index-url https://download.pytorch.org/whl/cpu
C:\VoiceAssistant\.venv\Scripts\pip.exe install -e ".[dev,windows]"

# 4. Configure .env and shared cache variables
Copy-Item C:\VoiceAssistant\app\.env.example C:\VoiceAssistant\app\.env
[Environment]::SetEnvironmentVariable("HF_HOME", "C:\VoiceAssistant\cache\huggingface", "Machine")
[Environment]::SetEnvironmentVariable("XDG_CACHE_HOME", "C:\VoiceAssistant\cache", "Machine")
```

### macOS 13+ (zsh)

```zsh
# 1. Create application, cache, and log directories
mkdir -p "$HOME/Library/Application Support/VoiceAssistant" \
  "$HOME/Library/Caches/VoiceAssistant/huggingface" \
  "$HOME/Library/Logs/VoiceAssistant"

# 2. Clone or copy repository
git clone https://example.org/voice-assistant.git \
  "$HOME/Library/Application Support/VoiceAssistant/app"
cd "$HOME/Library/Application Support/VoiceAssistant/app"

# 3. Create virtual environment and install CPU-only torch + package
python3.11 -m venv "$HOME/Library/Application Support/VoiceAssistant/.venv"
"$HOME/Library/Application Support/VoiceAssistant/.venv/bin/pip" install --upgrade pip
"$HOME/Library/Application Support/VoiceAssistant/.venv/bin/pip" install --no-cache-dir torch \
  --index-url https://download.pytorch.org/whl/cpu
"$HOME/Library/Application Support/VoiceAssistant/.venv/bin/pip" install -e ".[dev,macos]"

# 4. Copy .env
cp .env.example .env
```

Set cache paths in the LaunchAgent `EnvironmentVariables`:
- `HF_HOME`: `~/Library/Caches/VoiceAssistant/huggingface`
- `XDG_CACHE_HOME`: `~/Library/Caches/VoiceAssistant`

### First-Run Model Download & Smoke Test

On first run, the application downloads the Faster-Whisper `tiny` model (~75 MB) and Kokoro TTS weights (~330 MB) into `HF_HOME`.

Run the smoke test (loads ASR and TTS models, verifies microphone capture and speaker initialization, prints a JSON report, and exits `0` or `1`):

```bash
assistant --check
```

---

## 5. Service Management (per OS)

### Linux: Systemd User Unit (Recommended for Desktop / PulseAudio / PipeWire)

Create `~/.config/systemd/user/voice-assistant.service` for the `voiceassist` user:

```ini
[Unit]
Description=CPU-Only Voice Assistant
After=sound.target graphical-session.target

[Service]
Type=simple
WorkingDirectory=/opt/voice-assistant
EnvironmentFile=/etc/voice-assistant/.env
Environment=HF_HOME=/var/cache/voice-assistant/huggingface
Environment=XDG_CACHE_HOME=/var/cache/voice-assistant
ExecStart=/opt/voice-assistant/.venv/bin/python -m assistant.main
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
```

Enable lingering and manage the user service:

```bash
sudo loginctl enable-linger voiceassist
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user daemon-reload
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user enable --now voice-assistant.service
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user status voice-assistant.service
journalctl --user -u voice-assistant -f
```

### Linux: System-Wide Service Alternative (Headless ALSA)

Create `/etc/systemd/system/voice-assistant.service`:

```ini
[Unit]
Description=CPU-Only Voice Assistant (System Service)
After=sound.target network.target

[Service]
Type=simple
User=voiceassist
Group=audio
SupplementaryGroups=pulse-access video
WorkingDirectory=/opt/voice-assistant
EnvironmentFile=/etc/voice-assistant/.env
Environment=HF_HOME=/var/cache/voice-assistant/huggingface
Environment=XDG_CACHE_HOME=/var/cache/voice-assistant
ExecStart=/opt/voice-assistant/.venv/bin/python -m assistant.main
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now voice-assistant.service
sudo systemctl status voice-assistant.service
sudo journalctl -u voice-assistant -f
```

### Windows 10 / 11: NSSM (Primary) and Scheduled Task (Alternative)

Install NSSM and register the service (PowerShell as Administrator):

```powershell
winget install --id NSSM.NSSM -e --source winget
nssm install VoiceAssistant "C:\VoiceAssistant\.venv\Scripts\python.exe" "-m assistant.main"
nssm set VoiceAssistant AppDirectory "C:\VoiceAssistant\app"
nssm set VoiceAssistant AppEnvironmentExtra "HF_HOME=C:\VoiceAssistant\cache\huggingface" "XDG_CACHE_HOME=C:\VoiceAssistant\cache"
nssm set VoiceAssistant AppStdout "C:\VoiceAssistant\logs\stdout.log"
nssm set VoiceAssistant AppStderr "C:\VoiceAssistant\logs\stderr.log"
nssm set VoiceAssistant AppRotateFiles 1
nssm set VoiceAssistant AppRotateBytes 10485760
nssm start VoiceAssistant
nssm status VoiceAssistant
```

Manage NSSM service and view Windows Event Log:

```powershell
nssm restart VoiceAssistant
nssm stop VoiceAssistant
Get-EventLog -LogName Application -Source "nssm" -Newest 20
Get-Content C:\VoiceAssistant\logs\stdout.log -Tail 50 -Wait
```

PowerShell `schtasks` alternative (runs at logon with interactive audio session):

```powershell
$Action = New-ScheduledTaskAction -Execute "C:\VoiceAssistant\.venv\Scripts\python.exe" -Argument "-m assistant.main" -WorkingDirectory "C:\VoiceAssistant\app"
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName "VoiceAssistant" -Action $Action -Trigger $Trigger -Settings $Settings -RunLevel Limited
Start-ScheduledTask -TaskName "VoiceAssistant"
```

### macOS 13+: LaunchAgent

Create `~/Library/LaunchAgents/com.user.voiceassistant.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.user.voiceassistant</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/REPLACE_WITH_USERNAME/Library/Application Support/VoiceAssistant/.venv/bin/python</string>
    <string>-m</string>
    <string>assistant.main</string>
  </array>
  <key>WorkingDirectory</key>
  <string>/Users/REPLACE_WITH_USERNAME/Library/Application Support/VoiceAssistant/app</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HF_HOME</key>
    <string>/Users/REPLACE_WITH_USERNAME/Library/Caches/VoiceAssistant/huggingface</string>
    <key>XDG_CACHE_HOME</key>
    <string>/Users/REPLACE_WITH_USERNAME/Library/Caches/VoiceAssistant</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>/Users/REPLACE_WITH_USERNAME/Library/Logs/VoiceAssistant/stdout.log</string>
  <key>StandardErrorPath</key>
  <string>/Users/REPLACE_WITH_USERNAME/Library/Logs/VoiceAssistant/stderr.log</string>
</dict>
</plist>
```

Load, inspect, and tail logs:

```zsh
launchctl load -w ~/Library/LaunchAgents/com.user.voiceassistant.plist
launchctl list | grep com.user.voiceassistant
tail -f ~/Library/Logs/VoiceAssistant/stdout.log ~/Library/Logs/VoiceAssistant/stderr.log
# Stop and unload:
launchctl unload -w ~/Library/LaunchAgents/com.user.voiceassistant.plist
```

---

## 6. Audio Device Configuration

| Platform | List Devices | Set Default Device | Permissions / Notes |
| --- | --- | --- | --- |
| Linux (ALSA / PulseAudio / PipeWire) | `arecord -l` and `pactl list short sources` | `pactl set-default-source <name>` and `pactl set-default-sink <name>` | Add `voiceassist` to `audio` and `pulse-access` |
| Windows 10/11 | Settings -> System -> Sound | Select default Input and Output devices | Enable **Allow apps to access your microphone** |
| macOS 13+ | `system_profiler SPAudioDataType` | System Settings -> Sound | Grant **Microphone** and **Screen Recording** TCC access |
| Raspberry Pi OS | `arecord -l` | `~/.asoundrc` `defaults.pcm.card` | Disable conflicting onboard audio in `/boot/firmware/config.txt` |

### Linux Audio Verification

PipeWire exposes a PulseAudio-compatible socket via `pipewire-pulse`, so `pactl` works identically on both PulseAudio and PipeWire systems:

```bash
sudo usermod -aG audio,pulse-access voiceassist
arecord -l
pactl list short sources
pactl list short sinks
# Test 5-second capture and playback:
arecord -d 5 -f S16_LE -r 16000 -c 1 /tmp/test.wav
aplay /tmp/test.wav
rm -f /tmp/test.wav
```

### macOS TCC Permissions

On first launch, macOS displays Transparency, Consent, and Control (TCC) prompts for **Microphone** and **Screen Recording** (used by `OcrScreenTool` via `mss`). The grant is attached to the parent binary launching the agent (e.g., `Terminal.app`, `iTerm.app`, or `python3.11`). Verify under **System Settings -> Privacy & Security -> Microphone** and **Screen Recording**.

### Raspberry Pi 4 / 5 ALSA Configuration

If a USB microphone conflicts with the onboard headphone/HDMI audio card, disable onboard audio in `/boot/firmware/config.txt` by setting:

```ini
dtparam=audio=off
```

Pin the USB audio card index (example card `1`) in `/var/lib/voice-assistant/.asoundrc`:

```ini
defaults.pcm.card 1
defaults.ctl.card 1
```

---

## 7. Network & Firewall

- **Zero Runtime Outbound Calls**: Once installed and models are cached, `voice-assistant` makes **no outbound network connections** at runtime.
- **Install-Time Only Network Calls**:
  1. `pip` downloading Python wheels from PyPI and `download.pytorch.org`.
  2. First-run download of `faster-whisper` (`tiny`) and `kokoro` weights from HuggingFace (`huggingface.co`).
- **Localhost Display Binding**: `assistant-ws` binds strictly to `127.0.0.1:8765`. Do not set `ASSISTANT_WS_HOST=0.0.0.0`.

### Host Firewall Rules (Deny Inbound Port 8765)

```bash
# Ubuntu / Debian (ufw):
sudo ufw deny in from any to any port 8765 proto tcp

# Fedora (firewalld):
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" port protocol="tcp" port="8765" reject'
sudo firewall-cmd --reload
```

```powershell
# Windows Defender Firewall (PowerShell as Administrator):
New-NetFirewallRule -DisplayName "Block VoiceAssistant WS Inbound" `
  -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Block
```

```zsh
# macOS pf (add to /etc/pf.conf and reload):
# block drop in proto tcp from any to any port 8765
sudo pfctl -f /etc/pf.conf
```

### Optional LAN Reverse Proxy (TLS)

If remote viewing of the display is required, terminate TLS on a reverse proxy (Caddy example) and restrict access by IP. **Warning**: the WebSocket stream broadcasts live user speech transcripts; treat it as sensitive PII.

```caddyfile
assistant.internal.example.com {
    @blocked not remote_ip 192.168.1.0/24
    respond @blocked 403
    reverse_proxy 127.0.0.1:8765
}
```

---

## 8. File Layout & Permissions

| Path (Linux) | Owner | Mode | Purpose |
| --- | --- | --- | --- |
| `/opt/voice-assistant` | `root:voiceassist` | `0755` (files `0644`) | Application code and `.venv` (read-only to service user) |
| `/var/lib/voice-assistant` | `voiceassist:voiceassist` | `0750` | Service user home and persistent state |
| `/var/log/voice-assistant` | `voiceassist:voiceassist` | `0750` | Auxiliary logs (primary logs go to `journald`) |
| `/var/cache/voice-assistant` | `voiceassist:voiceassist` | `0750` | HuggingFace model cache (`HF_HOME`) and transient data |
| `/etc/voice-assistant/.env` | `root:voiceassist` | `0640` / `0600` | Runtime configuration (`0600` if owned by `voiceassist`) |

```bash
sudo chown -R root:voiceassist /opt/voice-assistant
sudo chmod -R u=rwX,g=rX,o=rX /opt/voice-assistant
sudo chown -R voiceassist:voiceassist /var/lib/voice-assistant /var/cache/voice-assistant /var/log/voice-assistant
sudo chmod 0750 /var/lib/voice-assistant /var/cache/voice-assistant /var/log/voice-assistant
sudo chown voiceassist:voiceassist /etc/voice-assistant/.env
sudo chmod 0600 /etc/voice-assistant/.env
```

Windows `icacls` equivalent restricting `C:\VoiceAssistant\app\.env` to Administrators and SYSTEM:

```powershell
icacls C:\VoiceAssistant\app\.env /inheritance:r
icacls C:\VoiceAssistant\app\.env /grant:r "Administrators:(F)" "SYSTEM:(R)"
```

---

## 9. Secrets & Config

- By default, `.env` contains **no secrets** (no API keys or passwords).
- If future extensions require credentials (such as an optional future LLM classifier key), store them in the OS keychain using Python `keyring` (`keyring.set_password("voice-assistant", "api_key", "...")`) rather than plaintext `.env`.

### `ASSISTANT_*` Environment Variables

| Variable | Type | Default | Valid Range / Values | Effect |
| --- | --- | --- | --- | --- |
| `ASSISTANT_LOG_LEVEL` | `str` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `structlog` verbosity |
| `ASSISTANT_ASR_MODEL` | `str` | `tiny` | `tiny`, `base`, `small` | Faster-Whisper CPU model size |
| `ASSISTANT_ASR_BEAM_SIZE` | `int` | `1` | `1` to `5` | Whisper decoding beam width |
| `ASSISTANT_TTS_LANG` | `str` | `a` | `a` (US EN), `b` (UK EN) | Kokoro `KPipeline` language code |
| `ASSISTANT_VAD_MODE` | `str` | `auto` | `auto`, `webrtc`, `energy` | `auto` selects `webrtc` on Unix, `energy` on Windows |
| `ASSISTANT_VAD_AGGRESSIVENESS` | `int` | `2` | `0` to `3` | WebRTC VAD sensitivity (higher = stricter speech filter) |
| `ASSISTANT_SILENCE_MS` | `int` | `800` | `200` to `5000` | Trailing silence before ending command capture |
| `ASSISTANT_MAX_RECORD_S` | `int` | `10` | `2` to `60` | Hard cap on single command recording duration |
| `ASSISTANT_WAKE_WORDS` | `str` | `assistant,hey assistant` | Comma-separated lowercase phrases | Wake phrases checked on rolling audio windows |
| `ASSISTANT_WAKE_WINDOW_MS` | `int` | `1500` | `500` to `5000` | Duration of each rolling wake-word capture window |
| `ASSISTANT_WS_HOST` | `str` | `127.0.0.1` | IPv4/IPv6 bind address | WebSocket display bind host |
| `ASSISTANT_WS_PORT` | `int` | `8765` | `1` to `65535` | WebSocket display TCP port |
| `ASSISTANT_TESSERACT_CMD` | `str` | `""` (None) | Filesystem path or empty | Explicit `tesseract` binary override |
| `ASSISTANT_CPU_THREADS` | `int` | `0` | `0` (auto) or `>= 1` | Pinned `torch`/OMP/MKL/Whisper thread count |

### Tuning Guidance

- **Raspberry Pi 5 / Dual-Core CPU**: Keep `ASSISTANT_ASR_MODEL=tiny`, `ASSISTANT_ASR_BEAM_SIZE=1`, `ASSISTANT_CPU_THREADS=2`, and `ASSISTANT_WAKE_WINDOW_MS=1500`. Expect ~400–800 ms ASR per 3 s utterance on Pi 5.
- **Noisy Rooms**: Increase `ASSISTANT_VAD_AGGRESSIVENESS=3` (Unix) and use a two-word wake phrase (`hey assistant`) to reduce false wakes.

---

## 10. Logging & Observability

- **Log Format**: `structlog` writes structured logs to `stdout` (`ASSISTANT_LOG_LEVEL=INFO` logs startup system info, model load times, and per-turn timing breakdowns `wake_ms`, `record_ms`, `asr_ms`, `match_ms`, `tts_ms`). For machine-ingested JSON logs in production, swap `ConsoleRenderer` for `structlog.processors.JSONRenderer()` in `src/assistant/logging_setup.py`.
- **Log Locations & Rotation**:
  - **Linux**: `journald` (`journalctl --user -u voice-assistant -f` or `sudo journalctl -u voice-assistant -f`). Configure `/etc/systemd/journald.conf` with `SystemMaxUse=500M`.
  - **Windows**: `C:\VoiceAssistant\logs\stdout.log` and `stderr.log` rotated automatically by NSSM (`AppRotateFiles=1`, `AppRotateBytes=10485760` = 10 MB).
  - **macOS**: `~/Library/Logs/VoiceAssistant/stdout.log` and `stderr.log`. Rotate via `/etc/newsyslog.d/voiceassistant.conf`:
    ```text
    /Users/REPLACE_WITH_USERNAME/Library/Logs/VoiceAssistant/*.log  644  5  10240  *  NJ
    ```
- **Health Checks**:
  - Linux: `systemctl --user is-active voice-assistant.service`
  - Windows: `nssm status VoiceAssistant`
  - macOS: `launchctl list | grep com.user.voiceassistant`
  - Display `/health` endpoint: `GET http://127.0.0.1:8765/health` returns `{"status":"ok","models_loaded":true}` (bound to loopback only).

---

## 11. Updates & Rollback

### Standard Update

```bash
cd /opt/voice-assistant
sudo git pull --ff-only
sudo /opt/voice-assistant/.venv/bin/pip install -e ".[dev,linux]"
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user restart voice-assistant.service
```

### Staged Rollout & Symlink Rollback (Linux)

Model weights remain shared in `HF_HOME=/var/cache/voice-assistant/huggingface` across releases.

```bash
# Deploy new release v0.2.0
sudo mkdir -p /opt/voice-assistant/releases/v0.2.0
sudo git clone --branch v0.2.0 https://example.org/voice-assistant.git /opt/voice-assistant/releases/v0.2.0
sudo python3.11 -m venv /opt/voice-assistant/releases/v0.2.0/.venv
sudo /opt/voice-assistant/releases/v0.2.0/.venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
sudo /opt/voice-assistant/releases/v0.2.0/.venv/bin/pip install -e "/opt/voice-assistant/releases/v0.2.0[linux]"
sudo ln -sfn /opt/voice-assistant/releases/v0.2.0 /opt/voice-assistant/current
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user restart voice-assistant.service

# Rollback to v0.1.0 if needed
sudo ln -sfn /opt/voice-assistant/releases/v0.1.0 /opt/voice-assistant/current
sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user restart voice-assistant.service
```

---

## 12. Backup & Restore

- **Back Up**: `/etc/voice-assistant/.env`, `/opt/voice-assistant/config/commands.yaml`, `/var/lib/voice-assistant`.
- **Do Not Back Up**: `/var/cache/voice-assistant` (HuggingFace models are re-downloadable) and transient per-turn WAV/screenshot files.

### Linux Backup & Restore

```bash
# Backup
sudo tar -czf /var/backups/voice-assistant-$(date +%F).tar.gz \
  /etc/voice-assistant/.env \
  /opt/voice-assistant/config/commands.yaml \
  /var/lib/voice-assistant

# Restore
sudo tar -xzf /var/backups/voice-assistant-2026-12-03.tar.gz -C /
```

### Windows Backup (`robocopy`)

```powershell
robocopy C:\VoiceAssistant\app D:\Backups\VoiceAssistant\app .env
robocopy C:\VoiceAssistant\app\config D:\Backups\VoiceAssistant\config commands.yaml
```

### macOS Backup (`rsync`)

```zsh
rsync -av "$HOME/Library/Application Support/VoiceAssistant/app/.env" \
  "$HOME/Library/Application Support/VoiceAssistant/app/config/commands.yaml" \
  "$HOME/Backups/VoiceAssistant/"
```

---

## 13. Security Hardening

1. **Dedicated Non-Root User**: Run as `voiceassist` with `/usr/sbin/nologin` and zero `sudo` privileges.
2. **File Permissions**: Restrict `.env` to mode `0600` (`voiceassist:voiceassist` or `root:voiceassist` `0640`).
3. **Firewall**: Block all inbound traffic to port `8765` from non-loopback interfaces.
4. **Audio Device Least Privilege**: Grant microphone/speaker access exclusively via `audio` / `pulse-access` group membership.
5. **Environment Isolation**: Pass config via systemd `EnvironmentFile` / NSSM `AppEnvironmentExtra` / launchd `EnvironmentVariables` rather than shell profiles.
6. **macOS Screen Recording Boundary**: `mss` screen capture for `ocr_screen` requires explicit macOS TCC Screen Recording approval—treat this as an intentional OS security boundary.
7. **Transcript Privacy**: The optional WebSocket display outputs spoken user transcripts; keep it bound to `127.0.0.1`.
8. **OS Mandatory Access Control**:
   - **Linux (AppArmor)**: Confine `/opt/voice-assistant/.venv/bin/python` to read `/opt/voice-assistant/**`, read/write `/var/cache/voice-assistant/**` and `/dev/snd/**`, and deny network sockets except `127.0.0.1:8765`.
   - **Windows**: Restrict execution of `C:\VoiceAssistant\.venv\Scripts\python.exe` via AppLocker path rules.
   - **macOS**: If packaged as an `.app` bundle, enable Hardened Runtime with `com.apple.security.device.audio-input`.

---

## 14. Troubleshooting Matrix

| Symptom | Likely Cause | Diagnostic Command | Fix |
| --- | --- | --- | --- |
| No mic detected | Missing `audio` group, wrong default source, or OS privacy block | `arecord -l` / `pactl list short sources` | Add user to `audio`, set default source, or enable OS mic privacy toggle |
| TTS produces no sound | Muted sink, wrong output device, or missing `paplay`/`aplay` | `pactl list short sinks` / `which paplay aplay` | Unmute/set default sink with `pactl` or install `pulseaudio-utils`/`alsa-utils` |
| High latency | `small` model on weak CPU, too many threads, or Pi thermal throttle | `vcgencmd measure_temp` (Pi) / check `asr_ms` in logs | Set `ASSISTANT_ASR_MODEL=tiny`, `ASSISTANT_CPU_THREADS=2`, add heatsink |
| Wake word never triggers | Low mic gain, noisy room, or window too short | Set `ASSISTANT_LOG_LEVEL=DEBUG` and inspect `wake_windows_dropped` | Increase mic gain, set `ASSISTANT_VAD_AGGRESSIVENESS=3`, try `1500`–`2000` ms |
| Service starts then exits | Broken venv path, missing `.env`, or missing `HF_HOME` write access | `journalctl -u voice-assistant -n 50` | Fix `ExecStart` path, verify `/etc/voice-assistant/.env`, `chown` cache dir |
| Tesseract not found | `tesseract` not in `PATH` or not installed | `which tesseract` / `Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe"` | Install `tesseract-ocr` or set `ASSISTANT_TESSERACT_CMD` |
| Display unreachable | Bound to `127.0.0.1`, firewall blocking, or port `8765` in use | `ss -tulpn \| grep 8765` / `netstat -ano \| findstr 8765` | Access via `http://127.0.0.1:8765` locally or change `ASSISTANT_WS_PORT` |
| Model download fails | Corporate proxy, `HF_HOME` read-only, or disk full | `df -h /var/cache/voice-assistant` | Free disk space, fix `chown voiceassist`, or pre-populate `HF_HOME` |

---

## 15. Operations Runbook

- **First-Time Install**: Install OS prerequisites -> install CPU-only `torch` -> install `voice-assistant` -> copy `.env` -> run `assistant --check` -> enable and start service -> verify `"Assistant ready"` is spoken.
- **Start / Stop / Restart**:
  - Linux: `systemctl --user {start|stop|restart} voice-assistant.service`
  - Windows: `nssm {start|stop|restart} VoiceAssistant`
  - macOS: `launchctl {load|unload} -w ~/Library/LaunchAgents/com.user.voiceassistant.plist`
- **Rotate Logs Manually**:
  - Linux: `sudo journalctl --rotate && sudo journalctl --vacuum-size=200M`
  - Windows: `nssm rotate VoiceAssistant`
  - macOS: `sudo newsyslog -F ~/Library/Logs/VoiceAssistant/*.log`
- **Change ASR Model Size**: Edit `ASSISTANT_ASR_MODEL=base` in `.env` -> restart service -> wait for first-run download.
- **Change Wake Words**: Edit `ASSISTANT_WAKE_WORDS=assistant,computer` in `.env` -> restart service.
- **Diagnose a Stuck Service**: Check process status (`systemctl status`), tail last 100 log lines, verify audio device is not locked by another app (`fuser -v /dev/snd/*`), and restart service.
- **Full Uninstall**:
  ```bash
  sudo -u voiceassist XDG_RUNTIME_DIR=/run/user/$(id -u voiceassist) systemctl --user disable --now voice-assistant.service
  sudo loginctl disable-linger voiceassist
  rm -f /home/voiceassist/.config/systemd/user/voice-assistant.service
  sudo rm -rf /opt/voice-assistant /etc/voice-assistant /var/lib/voice-assistant /var/cache/voice-assistant /var/log/voice-assistant
  sudo userdel voiceassist
  ```

---

## 16. Cost & Resource Expectations

- **Recurring Software/API Cost**: \$0.00/month (100% local CPU execution; zero cloud APIs).
- **Disk Footprint**: ~1.2 GB after installation (code, virtual environment, CPU PyTorch, Whisper `tiny`, Kokoro weights).
- **One-Time Network Bandwidth**: ~400–600 MB at initial setup (CPU `torch` wheel + model weights).

| Platform | Idle Power Draw | Active Turn Power Draw | Estimated Monthly Electricity (24/7 Idle) |
| --- | --- | --- | --- |
| Laptop / Mini-PC (x86_64) | 8–15 W | 25–45 W | ~6–11 kWh/month |
| Desktop PC (x86_64) | 35–60 W | 75–120 W | ~25–43 kWh/month |
| Raspberry Pi 5 (8 GB) | 3–5 W | 7–12 W | ~2.2–3.6 kWh/month |

---

## 17. Acceptance Criteria

- [ ] Service starts automatically on boot without an interactive logged-in user session.
- [ ] `"Assistant ready"` is spoken within 15 seconds of service start (with models cached).
- [ ] Wake word triggers reliably on 9/10 attempts at 1 meter distance in a quiet room.
- [ ] Each supported command responds within its platform latency target:

| Platform | Target End-to-End Command Latency (`tiny`) |
| --- | --- |
| Linux / Windows / macOS (x86_64 / Apple Silicon) | <= 1500 ms |
| Raspberry Pi 5 (8 GB) | <= 2500 ms |

- [ ] Structured logs are visible via the OS-native logging mechanism (`journalctl`, NSSM/Event Log, `~/Library/Logs`).
- [ ] Killing the process with `kill -9` (or Task Manager termination) triggers automatic restart within 10 seconds.
- [ ] Optional WebSocket display (`127.0.0.1:8765`) is reachable only from localhost and blocked externally.
- [ ] Zero outbound network connections occur during a 5-minute idle observation (`ss -tnp`, `netstat -b`, or `lsof -i`).

### Minimum Viable Production Deployment

For the most reliable, low-maintenance production footprint, deploy on **Ubuntu 24.04 LTS** using a **systemd user unit** (`voiceassist` with `loginctl enable-linger`), the **Whisper `tiny` (`int8`)** model with `ASSISTANT_CPU_THREADS=2`, and the **loopback-only display (`127.0.0.1:8765`)** disabled unless locally needed. Before declaring the host production-ready, all eight items in the Acceptance Criteria checklist above must pass, with particular verification of boot-time auto-start without login, `kill -9` recovery, loopback-only port binding, and zero outbound connections over a 5-minute idle window.
