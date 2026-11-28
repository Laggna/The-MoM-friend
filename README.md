# DDT MIS

**Dual-Transcript Meeting Intelligence System** — a Windows-first, local-first meeting recorder that captures your microphone and Windows system audio, transcribes both streams, diarizes remote speakers, merges the timeline, generates MOM through Groq, stores the result locally, and can read the MOM aloud.

## What is actually implemented

`Start → capture YOU + SYSTEM → Stop → Whisper → pyannote Community-1 → timestamp merge → Groq MOM → local SQLite/files → Piper/Windows TTS`

The transcript/STT/audio pipeline remains local. Only the transcript is sent to Groq when `GROQ_API_KEY` is configured. pyannote Community-1 is downloaded/loaded locally after Hugging Face authentication.

## Required setup

### 1. Virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Environment variables

Create `.env` from `.env.example` and put the real values in it. **Never paste API keys into chat or commit them.**

```text
GROQ_API_KEY=...
HF_TOKEN=...
```

The application imports `python-dotenv` automatically through `main.py` startup; if your shell already exports the variables, that also works.

### 4. Windows audio

Enable **Stereo Mix** for the output device you actually use. For a WhatsApp/Meet/Teams call, use earphones/headphones so the remote voice is routed through Windows audio instead of leaking into the microphone.

### 5. Piper voice

If Piper is installed but the voice file is absent, put the matching `en_US-lessac-medium.onnx` and its JSON file in `tts_voices/`. If Piper is unavailable, DDT MIS falls back to Windows local speech synthesis.

### 6. Run

```powershell
python main.py
```

Open `http://127.0.0.1:8000`.

### 7. Smoke test (no mic, models, or keys needed)

```powershell
python test_pipeline.py
```

## MVP workflow

1. Enter meeting title.
2. Click **Start Meeting**.
3. Conduct the call.
4. Click **Stop & Process**.
5. Wait for transcription/diarization/MOM generation.
6. Review transcript and MOM.
7. Use **Read MOM** or **Export**.

## Important technical notes

- Whisper is configured for automatic language detection, so English/Hindi/Hinglish can be transcribed without forcing `language="en"`.
- The microphone is captured at 16 kHz.
- Windows Stereo Mix is captured at the tested 44.1 kHz rate and resampled to 16 kHz before Whisper/pyannote.
- System-audio gain is bounded automatically because the tested Stereo Mix path produced an unusually low digital amplitude.
- pyannote Community-1 is real neural diarization, not the old volume-change heuristic.
- Groq uses structured JSON output so the MOM renderer receives predictable fields.
- Meeting files stay under `data/meetings/<id>/`.
- Raw audio is not persisted by the application.

## API

- `POST /api/meetings/start`
- `POST /api/meetings/{id}/stop`
- `GET /api/meetings`
- `GET /api/meetings/{id}/transcript`
- `GET /api/meetings/{id}/mom`
- `POST /api/meetings/{id}/read-mom`
- `GET /api/meetings/{id}/export`
- `DELETE /api/meetings/{id}`
- `GET /api/status`
- `GET /docs`

## Honest limitations

- Windows Stereo Mix availability depends on the audio driver/device configuration.
- pyannote Community-1 is CPU-heavy on laptops; first diarization can take time.
- Groq requires an internet connection and sends transcript text to Groq. If no Groq key is configured, the app still produces a transcript and a clearly marked fallback MOM.
- The project is an MVP, not a production security system.
