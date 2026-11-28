"""Central configuration for DDT MIS."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MEETINGS_DIR = DATA_DIR / "meetings"
LOG_DIR = DATA_DIR / "logs"
TTS_VOICE_DIR = PROJECT_ROOT / "tts_voices"

for directory in (DATA_DIR, MEETINGS_DIR, LOG_DIR, TTS_VOICE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Audio
SAMPLE_RATE = 16_000
SYSTEM_SAMPLE_RATE = 44_100
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_DURATION_MS // 1000
SYSTEM_CHUNK_SAMPLES = SYSTEM_SAMPLE_RATE * CHUNK_DURATION_MS // 1000

# VAD
VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_DURATION_MS = 250
VAD_MIN_SILENCE_DURATION_MS = 500

# Whisper
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "default")

# Pyannote Community-1
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
DIARIZATION_MAX_SPEAKERS = 2

# Groq
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Piper
TTS_MODEL = os.getenv("TTS_MODEL", "en_US-lessac-medium")
TTS_VOICE_DIR = TTS_VOICE_DIR

# Storage/security
DB_PATH = DATA_DIR / "ddt_mis.db"
ENABLE_AUDIO_DELETION = True

# API
API_HOST = "127.0.0.1"
API_PORT = 8000

# Meeting limits
DEFAULT_MEETING_TIMEOUT_SECONDS = 3600
