import os
import torch
import librosa

from transformers import Wav2Vec2Processor, HubertForCTC
from text_cleanup import normalize_for_storage

DATA_DIR = r"D:\School Files\School Notes\Fall 2025\CS 4742\Project 1\common-voice"
MODEL_ID = "facebook/hubert-large-ls960-ft"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Load model + processor once, keep them in memory
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model = HubertForCTC.from_pretrained(MODEL_ID).to(device)
model.eval()

def load_waveform_from_file(path, target_sr=16000):
    """Load any audio file and resample to 16 kHz mono"""
    wav, sr = librosa.load(path, sr=target_sr, mono=True)
    return wav, target_sr

def transcribe_file(audio_path: str):
    """
    Full pipeline for a single file:
    audio -> HuBERT STT -> raw text -> cleaned text
    Returns a dict with both versions
    """
    wav, sr = load_waveform_from_file(audio_path)

    inputs = processor(
        wav,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    pred_ids = torch.argmax(logits, dim=-1)
    raw_text = processor.batch_decode(pred_ids)[0]

    clean_text = normalize_for_storage(raw_text)

    return {
        "raw": raw_text,
        "clean": clean_text,
    }
