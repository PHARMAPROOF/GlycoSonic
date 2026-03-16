import numpy as np
import soundfile as sf
import os

sr = 16000
duration = 5.0

def generate_synthetic_voice(f0, jitter_amount, filename):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    f_jittered = f0 + np.random.randn(len(t)) * jitter_amount
    phase = np.cumsum(f_jittered * 2 * np.pi / sr)
    
    y = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    y += np.random.randn(len(t)) * 0.05
    y = y * 0.5
    sf.write(filename, y, sr, subtype='PCM_16')

os.makedirs("training_data/high", exist_ok=True)
os.makedirs("training_data/low", exist_ok=True)

print("Generating mock HIGH samples...")
for i in range(10):
    generate_synthetic_voice(120, 5.0, f"training_data/high/high_{i+1:03d}.wav")

print("Generating mock LOW samples...")
for i in range(10):
    generate_synthetic_voice(120, 1.0, f"training_data/low/low_{i+1:03d}.wav")

print("Done generating mock data.")
