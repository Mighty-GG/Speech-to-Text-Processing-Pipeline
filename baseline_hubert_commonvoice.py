import os
import torch
import librosa
from datasets import load_dataset
from transformers import Wav2Vec2Processor, HubertForCTC
from jiwer import wer
from text_cleanup import normalize_for_storage, normalize_for_wer
from gpt_refiner import refine_with_gpt


DATA_DIR = r"D:\School Files\School Notes\Fall 2025\CS 4742\Project 1\common-voice"
MODEL_ID = "facebook/hubert-large-ls960-ft"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_waveform(path):
    #mono, 16 kHz
    wav, sr = librosa.load(path, sr=16000, mono=True)
    return wav, sr

def main():
    #Path to CSV
    csv_path = os.path.join(DATA_DIR, "cv-valid-train.csv")

    #Load dataset
    ds = load_dataset(
        path="csv",
        data_files={"train": csv_path},
        delimiter=",",
    )["train"]

    print("Columns:", ds.column_names)

    #Small subset for a quick baseline
    ds = ds.select(range(30))

    #ASR model + processor
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = HubertForCTC.from_pretrained(MODEL_ID).to(device)
    model.eval()

    refs, hyps = [], []

    #save examples
    output_txt_path = os.path.join(DATA_DIR, "stt_examples.txt")

    with open(output_txt_path, "w", encoding="utf-8") as out_f:
        for i, ex in enumerate(ds):
            filename = ex["filename"]
            ref_raw = ex["text"]

            #Load audio
            audio_path = os.path.join(DATA_DIR, "cv-valid-train", filename)
            wav, sr = load_waveform(audio_path)

            #Run ASR
            inputs = processor(
                wav,
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(device)

            with torch.no_grad():
                logits = model(input_values).logits

            pred_ids = torch.argmax(logits, dim=-1)
            hyp_raw = processor.batch_decode(pred_ids)[0]

            #text cleanup pipeline
            ref_clean = normalize_for_storage(ref_raw)
            hyp_clean = normalize_for_storage(hyp_raw)

            #For WER: extra-normalized (no punctuation etc.)
            ref_for_wer = normalize_for_wer(ref_raw)
            hyp_for_wer = normalize_for_wer(hyp_raw)

            refs.append(ref_for_wer)
            hyps.append(hyp_for_wer)

            #console output (first 5 examples)
            if i < 5:
                print(f"\n=== Example {i} ===")
                print("REF raw:   ", ref_raw)
                print("HYP raw:   ", hyp_raw)
                print("REF clean: ", ref_clean)
                print("HYP clean: ", hyp_clean)

            #write every example to the txt file
            block = (
                f"=== Example {i} ===\n"
                f"Filename : {filename}\n"
                f"REF raw  : {ref_raw}\n"
                f"HYP raw  : {hyp_raw}\n"
                f"REF clean: {ref_clean}\n"
                f"HYP clean: {hyp_clean}\n\n"
            )
            out_f.write(block)

    #Compute WER
    baseline_wer = wer(refs, hyps)
    print(f"\nBaseline HuBERT WER on {len(refs)} samples: {baseline_wer:.3f}")
    print(f"Examples saved to: {output_txt_path}")


if __name__ == "__main__":
    main()
