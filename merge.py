"""Timestamp-aware merge of microphone and system transcripts."""

from dataclasses import dataclass
import json


@dataclass
class MergedTranscriptSegment:
    speaker: str
    start_time: float
    end_time: float
    text: str
    confidence: float
    source: str


class TranscriptMerger:
    def __init__(self):
        self.segments: list[MergedTranscriptSegment] = []

    def add_mic_transcript(self, transcript_segments):
        for seg in transcript_segments:
            if not seg.text.strip():
                continue
            self.segments.append(MergedTranscriptSegment(
                speaker="YOU", start_time=seg.start, end_time=seg.end,
                text=seg.text.strip(), confidence=seg.confidence, source="MIC"
            ))

    def add_system_transcript(self, transcript_segments, diarization_segments):
        for seg in transcript_segments:
            if not seg.text.strip():
                continue
            speaker = self._find_speaker(seg.start, seg.end, diarization_segments)
            self.segments.append(MergedTranscriptSegment(
                speaker=speaker, start_time=seg.start, end_time=seg.end,
                text=seg.text.strip(), confidence=seg.confidence, source="SYSTEM"
            ))

    @staticmethod
    def _find_speaker(start, end, diar_segments):
        best_overlap = 0.0
        best = "SPEAKER_1"
        for diar in diar_segments or []:
            overlap = max(0.0, min(end, diar.end) - max(start, diar.start))
            if overlap > best_overlap:
                best_overlap = overlap
                best = diar.speaker
        return best

    def get_merged_transcript(self):
        return sorted(self.segments, key=lambda s: (s.start_time, s.end_time))

    def to_markdown(self):
        lines = ["# Full Meeting Transcript", ""]
        for seg in self.get_merged_transcript():
            total = int(seg.start_time)
            h, rem = divmod(total, 3600)
            m, s = divmod(rem, 60)
            lines.append(f"[{h:02d}:{m:02d}:{s:02d}] **{seg.speaker}**: {seg.text}")
        if len(lines) == 2:
            lines.append("No speech was detected.")
        return "\n".join(lines) + "\n"

    def to_json(self):
        return json.dumps([
            {
                "speaker": s.speaker, "start_time": s.start_time,
                "end_time": s.end_time, "text": s.text,
                "confidence": s.confidence, "source": s.source,
            }
            for s in self.get_merged_transcript()
        ], indent=2)
