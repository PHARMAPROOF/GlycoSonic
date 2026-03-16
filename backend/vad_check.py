import numpy as np
import soundfile as sf


def is_too_noisy(wav_path, threshold=0.1):
    try:
        data, sr = sf.read(wav_path)
        if len(data.shape) > 1:
            data = data[:, 0]
        rms = np.sqrt(np.mean(data**2))
        return rms > threshold
    except Exception:
        return False


def get_duration(wav_path):
    try:
        data, sr = sf.read(wav_path)
        return len(data) / sr
    except Exception:
        return 0
