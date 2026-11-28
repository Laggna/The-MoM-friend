"""Fast preflight check for DDT MIS on Windows."""
import importlib.util
import os
import shutil

REQUIRED = [
    "numpy", "pyaudio", "torch", "silero_vad", "faster_whisper",
    "pyannote.audio", "groq", "fastapi", "uvicorn", "dotenv"
]

print("=== DDT MIS SETUP CHECK ===")
for name in REQUIRED:
    module = name.split(".")[0]
    print(f"{'OK  ' if importlib.util.find_spec(module) else 'MISS'} {name}")
print(f"{'OK  ' if os.getenv('GROQ_API_KEY') else 'MISS'} GROQ_API_KEY")
print(f"{'OK  ' if os.getenv('HF_TOKEN') else 'MISS'} HF_TOKEN")
print(f"{'OK  ' if shutil.which('piper') else 'INFO'} Piper executable")
print("===========================")
