import os
import glob
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer


def main():
    # Define paths
    # Adjust these paths based on your actual data location and config.
    data_format = "json"
    data_files = {
        "train": glob.glob("./preprocessed/*train*pixel*.json"),
        "test": glob.glob("./preprocessed/*test*pixel*.json"),
        "validation": glob.glob("./preprocessed/*val*pixel*.json"),
    }

    # # --- For Test ---
    # data_files = {
    #     "train": "./preprocessed/eth-train-8-12-pixel-multimodal.json",
    #     "test": "./preprocessed/eth-test-8-12-pixel.json",
    #     "validation": "./preprocessed/eth-val-8-12-pixel.json",
    # }
    # # --- For Test ---

    tokenizer_path = "./tokenizer/trajectoryspiece-pixel-bpe/"
    output_path = "./preprocessed/pretokenized-pixel-bpe/"

    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)

    print(f"Starting tokenization...")

    # Load dataset
    dataset = load_dataset(data_format, data_files=data_files)

    # # --- For Test ---
    # train_sample_size = 1000
    # val_sample_size = 100
    # test_sample_size = 100

    # sampled_train = dataset["train"].shuffle(seed=42).select(
    #     range(min(train_sample_size, len(dataset["train"]))))
    # sampled_val = dataset["validation"].shuffle(seed=42).select(
    #     range(min(val_sample_size, len(dataset["validation"]))))
    # sampled_test = dataset["test"].shuffle(seed=42).select(
    #     range(min(test_sample_size, len(dataset["test"]))))

    # sampled_dataset = DatasetDict({
    #     "train": sampled_train,
    #     "validation": sampled_val,
    #     "test": sampled_test
    # })
    # print("Sampled dataset size:", sampled_dataset)
    # # --- For Test ---

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    def tokenize_function(examples):
        observations = [obs[0] if isinstance(
            obs, list) else obs for obs in examples["observation"]]
        forecasts = [fc[0] if isinstance(
            fc, list) else fc for fc in examples["forecast"]]
        # Tokenize the texts
        model_inputs = tokenizer(
            observations,
            text_target=forecasts,
            max_length=512,
            truncation=True,
            padding="max_length",
        )
        return model_inputs

    # Apply the function to the dataset
    # The original columns are removed to save space.
    # tokenized_dataset = sampled_dataset.map(  # For Test
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=next(iter(dataset.values())).column_names
    )

    # Save the processed dataset
    tokenized_dataset.save_to_disk(output_path)
    print(f"Tokenization completed. Data saved to {output_path}")


if __name__ == '__main__':
    main()
