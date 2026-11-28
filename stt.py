"""Local speech-to-text using faster-whisper."""

from dataclasses import dataclass
import numpy as np

from config import SAMPLE_RATE, WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    confidence: float


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Simple dependency-free linear resampling for 1-D float audio."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or audio.size == 0:
        return audio
    new_length = max(1, round(audio.size * target_rate / source_rate))
    old_x = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, new_length, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


class SpeechToText:
    def __init__(self, model: str = WHISPER_MODEL, device: str = WHISPER_DEVICE):
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.model_name = model
        self.device = device
        compute_type = WHISPER_COMPUTE_TYPE
        if device == "cpu" and compute_type == "default":
            compute_type = "int8"
        from faster_whisper import WhisperModel
        print(f"[*] Loading Whisper '{model}' on {device} ({compute_type})...")
        self.model = WhisperModel(
            model,
            device=device,
            compute_type=compute_type,
            num_workers=2,
        )

    def transcribe(self, audio_data: np.ndarray, language: str | None = None) -> list[TranscriptSegment]:
        audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return []
        peak = float(np.max(np.abs(audio)))
        if peak > 1.5:
            audio = audio / 32768.0
        audio = np.clip(audio, -1.0, 1.0)

        try:
            segments, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            results = []
            for segment in segments:
                text = segment.text.strip()
                if not text:
                    continue
                avg_logprob = getattr(segment, "avg_logprob", None)
                confidence = 1.0 if avg_logprob is None else float(np.clip(np.exp(avg_logprob), 0.0, 1.0))
                results.append(TranscriptSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=text,
                    confidence=confidence,
                ))
            return results
        except Exception as exc:
            print(f"[ERROR] Transcription failed: {exc}")
            return []
