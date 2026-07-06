import os
from datasets import load_dataset
from asr_pipeline import transcribe_file, DATA_DIR

if __name__ == "__main__":
    #Load the same CSV you used for training
    csv_path = os.path.join(DATA_DIR, "cv-valid-train.csv")
    ds = load_dataset(
        "csv",
        data_files={"train": csv_path},
        delimiter=","
    )["train"]

    #Grab the first file from the dataset
    filename = ds[0]["filename"]
    print("Using filename from dataset:", filename)

    #If mp3s are in nested folders, adjust this join accordingly:
    #ex os.path.join(DATA_DIR, "cv-valid-train", "cv-valid-train", filename)
    sample_path = os.path.join(DATA_DIR, "cv-valid-train", filename)

    print("Full path:", sample_path)
    assert os.path.exists(sample_path), "Audio file path does not exist!"

    result = transcribe_file(sample_path)
    print("\nRAW:   ", result["raw"])
    print("CLEAN: ", result["clean"])
