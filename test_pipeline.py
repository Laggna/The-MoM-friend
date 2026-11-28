"""Offline smoke tests: no microphone, models, or API keys needed. Run: python test_pipeline.py"""
import numpy as np

from diarization import DiarizedSegment
from llm import MOMGenerator
from merge import TranscriptMerger
from stt import TranscriptSegment, resample_audio
from storage import MeetingStorage


def test_merge_and_fallback_mom():
    merger = TranscriptMerger()
    merger.add_mic_transcript([TranscriptSegment(0.0, 1.5, "Hello, let's start.", 1.0)])
    merger.add_system_transcript(
        [TranscriptSegment(2.0, 3.5, "Sure, the deadline is Friday.", 1.0)],
        [DiarizedSegment(0.0, 5.0, "SPEAKER_1")],
    )
    md = merger.to_markdown()
    assert md.index("**YOU**") < md.index("**SPEAKER_1**")
    mom = MOMGenerator(api_key="").generate_mom(md)
    assert "# Meeting Minutes" in mom and "Full Transcript" in mom


def test_empty_transcript():
    assert "No speech was detected" in TranscriptMerger().to_markdown()


def test_resample():
    out = resample_audio(np.ones(44_100, dtype=np.float32), 44_100, 16_000)
    assert abs(len(out) - 16_000) <= 1


def test_storage_roundtrip():
    store = MeetingStorage()
    meeting_id, _ = store.create_meeting("smoke")
    try:
        store.save_transcript(meeting_id, "t")
        store.save_mom(meeting_id, "m")
        store.finish_meeting(meeting_id, 1.0)
        assert store.read_file(meeting_id, "transcript_path") == "t"
        assert store.read_file(meeting_id, "mom_path") == "m"
        assert store.export_meeting(meeting_id, store.db_path.parent / "exports").exists()
    finally:
        store.delete_meeting(meeting_id)
    assert store.get_meeting(meeting_id) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("PIPELINE SMOKE TEST PASSED")
