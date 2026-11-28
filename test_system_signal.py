"""Five-second Stereo Mix diagnostic for the DDT MIS audio path."""
import time
import numpy as np
from audio import AudioCapture
from config import SYSTEM_SAMPLE_RATE

capture = AudioCapture()
print("Wear earphones/headphones.")
print("Start the call and have the other person speak.")
input("Press ENTER to record 5 seconds...")
capture.start()
time.sleep(5)
capture.stop()
segments = capture.get_segments()
capture.cleanup()
chunks = [s.audio_data for s in segments if s.source == "SYSTEM"]
if not chunks:
    print("NO SYSTEM AUDIO SEGMENTS FOUND")
    raise SystemExit(1)
audio = np.concatenate(chunks).astype(np.float32)
print("\n===== DDT MIS SYSTEM AUDIO CHECK =====")
print("Configured sample rate:", SYSTEM_SAMPLE_RATE)
print("Samples:", len(audio))
print("Duration:", len(audio) / SYSTEM_SAMPLE_RATE)
print("Peak:", float(np.max(np.abs(audio))))
print("RMS:", float(np.sqrt(np.mean(audio * audio))))
print("Non-zero:", int(np.count_nonzero(audio)))
print("======================================")
