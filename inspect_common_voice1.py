import os
from datasets import load_dataset
import librosa
import torch

DATA_DIR = r"D:\School Files\School Notes\Fall 2025\CS 4742\Project 1\common-voice"

def main():
    csv_path = os.path.join(DATA_DIR, "cv-valid-train.csv")

    ds = load_dataset(
        "csv",
        data_files={"train": csv_path},
        delimiter=","
    )["train"]

    print("Columns in CSV:", ds.column_names)

    #Just look at the first example
    ex = ds[0]
    filename = ex["filename"]              #ex "sample-000000.mp3"
    transcript = ex["text"]

    audio_path = os.path.join(DATA_DIR, "cv-valid-train", filename)
    print("Transcript:", transcript)
    print("Audio file path:", audio_path)

    #Load audio with librosa, resample to 16 kHz, mono
    waveform_np, sr = librosa.load(audio_path, sr=16000, mono=True)
    print("Waveform numpy shape:", waveform_np.shape)   # (time,)
    print("Sample rate:", sr)

    #Convert to pytorch tensor [1, time] for HuBeRT later
    waveform = torch.from_numpy(waveform_np).unsqueeze(0)
    print("Waveform torch shape:", waveform.shape)      # torch.Size([1, time])

if __name__ == "__main__":
    main()
