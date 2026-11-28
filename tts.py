"""Local TTS using Piper CLI when available, with Windows speech fallback."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading

try:
    import winsound
except ImportError:  # non-Windows: Piper playback unavailable
    winsound = None

from config import TTS_MODEL, TTS_VOICE_DIR


class TextToSpeech:
    def __init__(self, voice_dir: Path = TTS_VOICE_DIR, model_name: str = TTS_MODEL):
        self.voice_dir = Path(voice_dir)
        self.model_name = model_name
        self.voice_model = self.voice_dir / f"{model_name}.onnx"
        self.piper = shutil.which("piper")
        self.is_available = bool(self.piper or self._powershell_available())
        if self.piper:
            print(f"[OK] Piper found: {self.piper}")
        else:
            print("[WARN] Piper executable not found; Windows speech fallback will be used.")

    @staticmethod
    def _powershell_available():
        return bool(shutil.which("powershell") or shutil.which("pwsh"))

    def speak(self, text: str) -> bool:
        clean = re.sub(r"[#*_`>-]", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            return False
        threading.Thread(target=self._speak_blocking, args=(clean,), daemon=True).start()
        return True

    def _speak_blocking(self, text: str):
        if self.piper and winsound and self.voice_model.exists():
            wav = Path(tempfile.mkstemp(suffix=".wav")[1])
            try:
                subprocess.run(
                    [self.piper, "--model", str(self.voice_model), "--output_file", str(wav)],
                    input=text,
                    text=True,
                    capture_output=True,
                    timeout=120,
                    check=True,
                )
                winsound.PlaySound(str(wav), winsound.SND_FILENAME)
                return
            except Exception as exc:
                print(f"[WARN] Piper playback failed: {exc}")
            finally:
                try:
                    wav.unlink(missing_ok=True)
                except Exception:
                    pass

        # Windows built-in local speech fallback. No network call.
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if not shell:
            return
        safe = text.replace("'", "''")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe}');"
        )
        try:
            subprocess.run([shell, "-NoProfile", "-Command", script], timeout=120)
        except Exception as exc:
            print(f"[WARN] Windows TTS failed: {exc}")
