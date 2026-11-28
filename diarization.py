"""Real speaker diarization using pyannote Community-1."""

import os
from dataclasses import dataclass
from typing import List

import numpy as np

from config import DIARIZATION_MODEL, DIARIZATION_MAX_SPEAKERS, SAMPLE_RATE


@dataclass
class DiarizedSegment:
    start: float
    end: float
    speaker: str
    confidence: float = 1.0


class SpeakerDiarizer:
    def __init__(self):
        import torch
        from pyannote.audio import Pipeline

        token = os.getenv("HF_TOKEN", "")
        if not token:
            raise RuntimeError("HF_TOKEN is not set. Set it in this terminal before running DDT MIS.")
        print("[*] Loading pyannote Community-1...")
        self.pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)
        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
            print("[OK] Diarization using CUDA")
        else:
            print("[OK] Diarization using CPU")

    def detect_speakers(
        self,
        audio_data: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        num_speakers: int = DIARIZATION_MAX_SPEAKERS,
    ) -> List[DiarizedSegment]:
        if audio_data is None or len(audio_data) == 0:
            return []

        import torch

        audio = np.asarray(audio_data, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.5:
            audio = audio / 32768.0
        audio = np.clip(audio, -1.0, 1.0)

        waveform = torch.from_numpy(audio).unsqueeze(0)
        output = self.pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            max_speakers=num_speakers,
        )

        annotation = getattr(output, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = output.speaker_diarization

        # Keep labels stable and human-friendly.
        label_map: dict[str, str] = {}
        result: List[DiarizedSegment] = []
        for turn, _, raw_label in annotation.itertracks(yield_label=True):
            if raw_label not in label_map:
                label_map[raw_label] = f"SPEAKER_{len(label_map) + 1}"
            result.append(DiarizedSegment(
                start=float(turn.start),
                end=float(turn.end),
                speaker=label_map[raw_label],
                confidence=1.0,
            ))
        return result


# Backwards-compatible name for old imports.
SimpleDiarizer = SpeakerDiarizer
