import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from disvoice.glottal import Glottal
from disvoice.phonation import Phonation
from disvoice.prosody import Prosody


def extract_features_from_wav(wav_path):
    features = []

    glottal = Glottal()
    phonation = Phonation()
    prosody = Prosody()

    try:
        g_feat = glottal.extract_features_file(wav_path, static=True, plots=False, fmt="npy")
        if g_feat is not None and len(g_feat) > 0:
            g_arr = np.array(g_feat).flatten()
            features.extend(g_arr.tolist())
    except Exception as e:
        print(f"Glottal extraction warning for {wav_path}: {e}")

    try:
        p_feat = phonation.extract_features_file(wav_path, static=True, plots=False, fmt="npy")
        if p_feat is not None and len(p_feat) > 0:
            p_arr = np.array(p_feat).flatten()
            features.extend(p_arr.tolist())
    except Exception as e:
        print(f"Phonation extraction warning for {wav_path}: {e}")

    try:
        pr_feat = prosody.extract_features_file(wav_path, static=True, plots=False, fmt="npy")
        if pr_feat is not None and len(pr_feat) > 0:
            pr_arr = np.array(pr_feat).flatten()
            features.extend(pr_arr.tolist())
    except Exception as e:
        print(f"Prosody extraction warning for {wav_path}: {e}")

    if len(features) == 0:
        return None

    return np.array(features)


def load_dataset(data_dir):
    X = []
    y = []

    high_dir = os.path.join(data_dir, "high")
    for fname in sorted(os.listdir(high_dir)):
        if fname.endswith(".wav"):
            fpath = os.path.join(high_dir, fname)
            print(f"Processing HIGH: {fname}")
            feat = extract_features_from_wav(fpath)
            if feat is not None:
                X.append(feat)
                y.append(1)

    low_dir = os.path.join(data_dir, "low")
    for fname in sorted(os.listdir(low_dir)):
        if fname.endswith(".wav"):
            fpath = os.path.join(low_dir, fname)
            print(f"Processing LOW: {fname}")
            feat = extract_features_from_wav(fpath)
            if feat is not None:
                X.append(feat)
                y.append(0)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    print("Loading dataset and extracting features...")
    X, y = load_dataset("training_data")
    print(f"Dataset shape: {X.shape}")
    print(f"Labels: {y.shape} | HIGH: {sum(y==1)} | LOW: {sum(y==0)}")
    np.save("models/X_raw.npy", X)
    np.save("models/y_labels.npy", y)
    print("Saved to models/X_raw.npy and models/y_labels.npy")
