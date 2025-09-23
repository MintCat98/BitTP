import glob
from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np
from tqdm import tqdm


TOKENIZER_PATH = "./tokenizer/trajectoryspiece-pixel-bpe"


# Load tokenizer
model_name = "microsoft/bitnet-b1.58-2B-4T-bf16"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

# Load dataset
data_files = glob.glob("./preprocessed/*pixel*.json")
dataset = load_dataset("json", data_files=data_files)

# Print dataset features to find the correct column name
print("Dataset features:")
print(dataset['train'].features)

# Analyze sequence lengths
lengths = []
observation_column = 'observation'
forecast_column = 'forecast'

for item in tqdm(dataset['train'], desc="Analyzing dataset"):
    # Combine observation and forecast to create the full text sequence
    full_text = ""
    if observation_column in item and item[observation_column]:
        full_text += item[observation_column]
    if forecast_column in item and item[forecast_column]:
        # Add a space for separation, though the tokenizer might handle it.
        full_text += " " + item[forecast_column]

    if full_text:
        tokens = tokenizer.encode(full_text)
        lengths.append(len(tokens))

if lengths:
    output_file = "./logs/analysis_results.txt"
    with open(output_file, "w") as f:
        f.write(f"Analyzed {len(lengths)} samples.\n")
        f.write(f"Min length: {np.min(lengths)}\n")
        f.write(f"Max length: {np.max(lengths)}\n")
        f.write(f"Mean length: {np.mean(lengths):.2f}\n")
        f.write(f"Median length: {np.median(lengths)}\n")
        f.write(f"75th percentile: {np.percentile(lengths, 75)}\n")
        f.write(f"90th percentile: {np.percentile(lengths, 90)}\n")
        f.write(f"95th percentile: {np.percentile(lengths, 95)}\n")
        f.write(f"99th percentile: {np.percentile(lengths, 99)}\n")

    print(f"\nAnalyzed {len(lengths)} samples.")
    print(f"Min length: {np.min(lengths)}")
    print(f"Max length: {np.max(lengths)}")
    print(f"Mean length: {np.mean(lengths):.2f}")
    print(f"Median length: {np.median(lengths)}")
    print(f"75th percentile: {np.percentile(lengths, 75)}")
    print(f"90th percentile: {np.percentile(lengths, 90)}")
    print(f"95th percentile: {np.percentile(lengths, 95)}")
    print(f"99th percentile: {np.percentile(lengths, 99)}")
    print(f"\nResults also saved to {output_file}")
else:
    print(f"\nCould not find any text in the '{observation_column}' or '{forecast_column}' columns.")
    print("Please check the dataset features printed above and the column names in the script.")
