"""Windows dual-stream microphone + Stereo Mix capture."""

from dataclasses import dataclass
from typing import Optional
import queue
import threading
import time

import numpy as np
import pyaudio

from config import SAMPLE_RATE, CHUNK_SAMPLES, SYSTEM_SAMPLE_RATE, SYSTEM_CHUNK_SAMPLES


@dataclass
class AudioSegment:
    timestamp: float
    audio_data: np.ndarray
    source: str  # YOU or SYSTEM
    duration_ms: float


class AudioCapture:
    """Capture the user's microphone and Windows Stereo Mix independently."""

    def __init__(self):
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.start_time: Optional[float] = None
        self.mic_queue: queue.Queue[AudioSegment] = queue.Queue()
        self.system_queue: queue.Queue[AudioSegment] = queue.Queue()
        self.mic_thread: Optional[threading.Thread] = None
        self.system_thread: Optional[threading.Thread] = None
        self.errors: list[str] = []

    def _get_mic_device_index(self) -> int:
        return int(self.audio.get_default_input_device_info()["index"])

    def _get_loopback_device_index(self) -> Optional[int]:
        candidates = []
        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            name = str(info["name"]).lower()
            host_api = self.audio.get_host_api_info_by_index(info["hostApi"])["name"].lower()
            if ("stereo mix" in name or "what u hear" in name or "loopback" in name) and info["maxInputChannels"] >= 2:
                score = 0
                if "wasapi" in host_api:
                    score += 10
                if "stereo mix" in name:
                    score += 5
                candidates.append((score, i, info))
        if not candidates:
            return None
        candidates.sort(reverse=True, key=lambda x: x[0])
        return candidates[0][1]

    def start(self):
        if self.is_recording:
            return
        self.is_recording = True
        self.start_time = time.perf_counter()
        self.errors.clear()

        self.mic_thread = threading.Thread(target=self._capture_mic, daemon=True)
        self.mic_thread.start()

        loopback = self._get_loopback_device_index()
        if loopback is None:
            message = "Stereo Mix/loopback input was not found; system audio will be unavailable."
            self.errors.append(message)
            print(f"[WARN] {message}")
        else:
            print(f"[OK] System audio device index: {loopback}")
            self.system_thread = threading.Thread(
                target=self._capture_system, args=(loopback,), daemon=True
            )
            self.system_thread.start()

    def stop(self):
        self.is_recording = False
        for thread in (self.mic_thread, self.system_thread):
            if thread and thread.is_alive():
                thread.join(timeout=3)

    def _capture_mic(self):
        stream = None
        try:
            device_index = self._get_mic_device_index()
            stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=CHUNK_SAMPLES,
            )
            while self.is_recording:
                data = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
                samples = np.frombuffer(data, dtype=np.float32).copy()
                self.mic_queue.put(AudioSegment(
                    timestamp=time.perf_counter() - self.start_time,
                    audio_data=samples,
                    source="YOU",
                    duration_ms=len(samples) * 1000 / SAMPLE_RATE,
                ))
        except Exception as exc:
            self.errors.append(f"Microphone capture: {exc}")
            print(f"[ERROR] Microphone capture: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass

    def _capture_system(self, device_index: int):
        stream = None
        try:
            stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=2,
                rate=SYSTEM_SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=SYSTEM_CHUNK_SAMPLES,
            )
            while self.is_recording:
                data = stream.read(SYSTEM_CHUNK_SAMPLES, exception_on_overflow=False)
                raw = np.frombuffer(data, dtype=np.int16).copy()
                if raw.size < 2:
                    continue
                stereo = raw.reshape(-1, 2).astype(np.float32)
                mono = stereo.mean(axis=1)

                # Windows Stereo Mix can arrive at a very low digital level.
                # Apply bounded automatic gain so Whisper/pyannote receive a useful signal.
                normalized = mono / 32768.0
                rms = float(np.sqrt(np.mean(normalized * normalized))) if normalized.size else 0.0
                peak = float(np.max(np.abs(normalized))) if normalized.size else 0.0
                if rms > 1e-7 and peak > 1e-6:
                    gain = min(50.0, 0.08 / rms)
                    normalized = np.clip(normalized * gain, -1.0, 1.0)

                self.system_queue.put(AudioSegment(
                    timestamp=time.perf_counter() - self.start_time,
                    audio_data=normalized.astype(np.float32),
                    source="SYSTEM",
                    duration_ms=len(normalized) * 1000 / SYSTEM_SAMPLE_RATE,
                ))
        except Exception as exc:
            self.errors.append(f"System audio capture: {exc}")
            print(f"[ERROR] System audio capture: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass

    def get_segments(self) -> list[AudioSegment]:
        segments: list[AudioSegment] = []
        for q in (self.mic_queue, self.system_queue):
            while True:
                try:
                    segments.append(q.get_nowait())
                except queue.Empty:
                    break
        segments.sort(key=lambda item: item.timestamp)
        return segments

    def drain_all(self) -> list[AudioSegment]:
        """Stop capture and return every segment still buffered."""
        self.stop()
        return self.get_segments()

    def cleanup(self):
        self.stop()
        try:
            self.audio.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    capture = AudioCapture()
    print("Starting dual-stream capture for 10 seconds...")
    capture.start()
    try:
        end = time.time() + 10
        while time.time() < end:
            for segment in capture.get_segments():
                print(f"[{segment.source}] {segment.timestamp:.2f}s {len(segment.audio_data)} samples")
            time.sleep(0.1)
    finally:
        capture.cleanup()
