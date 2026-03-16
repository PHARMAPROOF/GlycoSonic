import librosa
import soundfile as sf
import os

def convert_wav(input_path, output_path):
    y, sr = librosa.load(input_path, sr=16000, mono=True)
    sf.write(output_path, y, 16000, subtype='PCM_16')
    print(f"Converted: {output_path}")

input_dir = "training_data/high"
for fname in os.listdir(input_dir):
    if fname.endswith(".wav") or fname.endswith(".m4a") or fname.endswith(".mp3"):
        convert_wav(
            os.path.join(input_dir, fname),
            os.path.join(input_dir, fname.replace(fname.split(".")[-1], "wav"))
        )

input_dir = "training_data/low"
for fname in os.listdir(input_dir):
    if fname.endswith(".wav") or fname.endswith(".m4a") or fname.endswith(".mp3"):
        convert_wav(
            os.path.join(input_dir, fname),
            os.path.join(input_dir, fname.replace(fname.split(".")[-1], "wav"))
        )
