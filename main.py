"""DDT MIS - local-first meeting intelligence application."""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from config import API_HOST, API_PORT, SAMPLE_RATE, SYSTEM_SAMPLE_RATE
from audio import AudioCapture
from stt import SpeechToText, resample_audio
from diarization import SpeakerDiarizer
from llm import MOMGenerator
from tts import TextToSpeech
from storage import MeetingStorage
from security import get_security_manager


class StartMeetingRequest(BaseModel):
    title: str = Field(default="Untitled Meeting", max_length=200)


class StopMeetingResponse(BaseModel):
    meeting_id: str
    status: str
    transcript_ready: bool
    mom_ready: bool


class AppState:
    def __init__(self):
        self.current_meeting_id: Optional[str] = None
        self.is_recording = False
        self.audio_capture: Optional[AudioCapture] = None
        self.recording_started_at: Optional[float] = None
        self.stt: Optional[SpeechToText] = None
        self.diarizer: Optional[SpeakerDiarizer] = None
        self.tts: Optional[TextToSpeech] = None
        self.storage: Optional[MeetingStorage] = None
        self.security = get_security_manager()
        self.processing = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[*] Starting DDT MIS...")
    state.stt = SpeechToText()
    state.tts = TextToSpeech()
    state.storage = MeetingStorage()
    print("[OK] DDT MIS ready")
    yield
    if state.audio_capture:
        state.audio_capture.cleanup()
    print("[OK] Shutdown complete")


app = FastAPI(title="DDT MIS", description="Dual-Transcript Meeting Intelligence System", lifespan=lifespan)


def require_local_key(authorization: Optional[str]):
    # localhost-only is the primary boundary. If the client supplies a key, validate it.
    if authorization and not state.security.validate_api_key(authorization):
        raise HTTPException(status_code=401, detail="Invalid local API key")


def _collect_audio(capture: AudioCapture):
    segments = capture.drain_all()
    mic = [s.audio_data for s in segments if s.source == "YOU"]
    system = [s.audio_data for s in segments if s.source == "SYSTEM"]
    mic_data = np.concatenate(mic).astype(np.float32) if mic else np.empty(0, dtype=np.float32)
    system_data = np.concatenate(system).astype(np.float32) if system else np.empty(0, dtype=np.float32)
    return mic_data, system_data


def _process_meeting(meeting_id: str, capture: AudioCapture, started_at: float):
    mic_data, system_data = _collect_audio(capture)
    duration = max(0.0, time.perf_counter() - started_at)

    if mic_data.size == 0 and system_data.size == 0:
        raise RuntimeError("No audio was captured.")

    print("[*] Transcribing microphone...")
    mic_segments = state.stt.transcribe(mic_data) if mic_data.size else []

    print("[*] Preparing system audio...")
    system_16k = resample_audio(system_data, SYSTEM_SAMPLE_RATE, SAMPLE_RATE) if system_data.size else np.empty(0, dtype=np.float32)

    print("[*] Transcribing system audio...")
    system_transcript = state.stt.transcribe(system_16k) if system_16k.size else []

    diar_segments = []
    if system_16k.size:
        try:
            if state.diarizer is None:
                state.diarizer = SpeakerDiarizer()
            print("[*] Running speaker diarization...")
            diar_segments = state.diarizer.detect_speakers(system_16k, SAMPLE_RATE, 2)
        except Exception as exc:
            print(f"[WARN] Diarization unavailable: {exc}")
            # A single remote speaker is still a useful transcript fallback.
            from diarization import DiarizedSegment
            diar_segments = [DiarizedSegment(0.0, len(system_16k) / SAMPLE_RATE, "SPEAKER_1", 0.5)]

    from merge import TranscriptMerger
    merger = TranscriptMerger()
    merger.add_mic_transcript(mic_segments)
    merger.add_system_transcript(system_transcript, diar_segments)
    transcript_md = merger.to_markdown()

    print("[*] Generating MOM with Groq (if configured)...")
    mom_generator = MOMGenerator()
    mom = mom_generator.generate_mom(transcript_md)

    state.storage.save_transcript(meeting_id, transcript_md)
    state.storage.save_mom(meeting_id, mom)
    state.storage.save_metadata(meeting_id, {
        "duration_seconds": duration,
        "participants": sorted({s.speaker for s in merger.get_merged_transcript()}),
        "mic_segments": len(mic_segments),
        "system_segments": len(system_transcript),
        "system_audio_captured": bool(system_data.size),
        "groq_enabled": mom_generator.is_available,
    })
    state.storage.finish_meeting(meeting_id, duration)
    print(f"[OK] Meeting processed: {meeting_id}")


@app.get("/", response_class=HTMLResponse)
async def root():
    ui = Path(__file__).parent / "index.html"
    if not ui.exists():
        return HTMLResponse("<h1>DDT MIS</h1><p>index.html is missing.</p>", status_code=500)
    return ui.read_text(encoding="utf-8")


@app.post("/api/meetings/start")
async def start_meeting(request: StartMeetingRequest, authorization: Optional[str] = Header(None)):
    require_local_key(authorization)
    if state.is_recording or state.processing:
        raise HTTPException(status_code=409, detail="A meeting is already active or being processed.")
    meeting_id, _ = state.storage.create_meeting(request.title)
    capture = AudioCapture()
    try:
        capture.start()
    except Exception as exc:
        capture.cleanup()
        state.storage.delete_meeting(meeting_id)
        raise HTTPException(status_code=500, detail=f"Could not start audio capture: {exc}")
    state.audio_capture = capture
    state.current_meeting_id = meeting_id
    state.is_recording = True
    state.recording_started_at = time.perf_counter()
    return {"meeting_id": meeting_id, "status": "recording", "system_audio_available": not bool(capture.errors)}


@app.post("/api/meetings/{meeting_id}/stop", response_model=StopMeetingResponse)
async def stop_meeting(meeting_id: str):
    if not state.is_recording or state.current_meeting_id != meeting_id or not state.audio_capture:
        raise HTTPException(status_code=400, detail="No matching meeting is recording.")
    state.is_recording = False
    state.processing = True
    capture = state.audio_capture
    started_at = state.recording_started_at or time.perf_counter()
    state.audio_capture = None
    try:
        await asyncio.to_thread(_process_meeting, meeting_id, capture, started_at)
        return StopMeetingResponse(meeting_id=meeting_id, status="complete", transcript_ready=True, mom_ready=True)
    except Exception as exc:
        print(f"[ERROR] Processing failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        capture.cleanup()
        state.current_meeting_id = None
        state.recording_started_at = None
        state.processing = False


@app.get("/api/meetings")
async def list_meetings():
    return {"meetings": state.storage.list_meetings()}


@app.get("/api/meetings/{meeting_id}/transcript")
async def get_transcript(meeting_id: str):
    content = state.storage.read_file(meeting_id, "transcript_path")
    if content is None:
        raise HTTPException(status_code=404, detail="Transcript not found")
    return {"meeting_id": meeting_id, "transcript": content}


@app.get("/api/meetings/{meeting_id}/mom")
async def get_mom(meeting_id: str):
    content = state.storage.read_file(meeting_id, "mom_path")
    if content is None:
        raise HTTPException(status_code=404, detail="MOM not found")
    return {"meeting_id": meeting_id, "mom": content}


@app.post("/api/meetings/{meeting_id}/read-mom")
async def read_mom(meeting_id: str):
    content = state.storage.read_file(meeting_id, "mom_path")
    if content is None:
        raise HTTPException(status_code=404, detail="MOM not found")
    if not state.tts or not state.tts.is_available:
        raise HTTPException(status_code=503, detail="TTS is unavailable")
    return {"meeting_id": meeting_id, "status": "reading" if state.tts.speak(content) else "failed"}


@app.get("/api/meetings/{meeting_id}/export")
async def export_meeting(meeting_id: str):
    export_dir = Path(__file__).parent / "data" / "exports"
    path = state.storage.export_meeting(meeting_id, export_dir)
    return FileResponse(path, filename=path.name, media_type="application/zip")


@app.delete("/api/meetings/{meeting_id}")
async def delete_meeting(meeting_id: str):
    try:
        state.storage.delete_meeting(meeting_id)
        return {"meeting_id": meeting_id, "status": "deleted"}
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Meeting not found")


@app.get("/api/status")
async def status():
    return {
        "app": "DDT MIS",
        "recording": state.is_recording,
        "processing": state.processing,
        "current_meeting_id": state.current_meeting_id,
        "whisper_loaded": state.stt is not None,
        "diarization_loaded": state.diarizer is not None,
        "tts_available": bool(state.tts and state.tts.is_available),
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "hf_token_configured": bool(os.getenv("HF_TOKEN")),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
