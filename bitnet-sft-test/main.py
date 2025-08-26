import os
import logging
import torch
from torch import profiler
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

# TODO: Load datasets from new huggingface hub

TOKENIZER_PATH = "./tokenizer/trajectoryspiece-pixel-bpe"
PRETOKENIZED_DATA_PATH = "./preprocessed/pretokenized-pixel-bpe"


def setup_logging():
    """Configures logging to file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("./logs/training.log"),
            logging.StreamHandler()
        ]
    )


def run_training():
    """Main function to run the fine-tuning process."""
    # 1. Load model and tokenizer
    model_name = "microsoft/bitnet-b1.58-2B-4T-bf16"
    logging.info(f"Loading model: {model_name}")
    logging.info(f"Loading tokenizer from: {TOKENIZER_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Ensure model_input_names are set for pre-tokenized dataset
    tokenizer.model_input_names = ["input_ids", "attention_mask"]

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        # device_map="auto",
    )
    logging.info(f"Model loaded: {model_name}")

    # 2. Load dataset
    logging.info(
        f"Loading pre-tokenized dataset from: {PRETOKENIZED_DATA_PATH}")
    dataset = load_from_disk(PRETOKENIZED_DATA_PATH)
    logging.info("Pre-tokenized dataset loaded successfully!")

    # 3. Training Parameters
    training_args = SFTConfig(
        output_dir="./results",
        learning_rate=8e-4,
        num_train_epochs=8,
        logging_dir="logs",
        logging_steps=100,
        bf16=True,
        # Per GPU batch size
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=160,
        packing=False,
        # Checkpointing
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=1,
        # Dataloading Pipelining
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
    )

    # 4. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        formatting_func=None,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=training_args,
    )

    # 5. Start training with profiler
    logging.info("Starting training...")
    trainer.train()
    logging.info("Training finished!")

    # 6. Save the final best model
    final_model_path = "./results/final_model"
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    logging.info(f"Best model saved to {final_model_path}")


if __name__ == "__main__":
    setup_logging()
    run_training()
