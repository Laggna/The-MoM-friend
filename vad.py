"""Silero VAD wrapper used as a lightweight speech gate."""

from dataclasses import dataclass
import numpy as np
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

from config import SAMPLE_RATE, VAD_THRESHOLD, VAD_MIN_SPEECH_DURATION_MS, VAD_MIN_SILENCE_DURATION_MS


@dataclass
class SpeechSegment:
    start_ms: int
    end_ms: int
    confidence: float


class VoiceActivityDetector:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_silero_vad().to(self.device)
        self.model.eval()

    def detect_speech(self, audio_data: np.ndarray, sample_rate: int = SAMPLE_RATE):
        audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return []
        peak = float(np.max(np.abs(audio)))
        if peak > 1.5:
            audio = audio / 32768.0
        tensor = torch.from_numpy(np.clip(audio, -1, 1)).to(self.device)
        try:
            timestamps = get_speech_timestamps(
                tensor,
                self.model,
                sampling_rate=sample_rate,
                threshold=VAD_THRESHOLD,
                min_speech_duration_ms=VAD_MIN_SPEECH_DURATION_MS,
                min_silence_duration_ms=VAD_MIN_SILENCE_DURATION_MS,
                return_seconds=False,
            )
            return [SpeechSegment(
                start_ms=int(ts["start"] * 1000 / sample_rate),
                end_ms=int(ts["end"] * 1000 / sample_rate),
                confidence=1.0,
            ) for ts in timestamps]
        except Exception as exc:
            print(f"[WARN] VAD failed: {exc}")
            return []
