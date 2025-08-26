A Test Repo for Fine-tuning the BitNet

## Configuration

**- Symbolic Links:**

1. Make a Symbolic Link for Datasets:
    ```shell
    ln -s /home/data1/isl_mckang/scratch/LMTraj/preprocessed preprocessed
    ```

2. Make a Symbolic Link for Tokenizers:
    ```shell
    ln -s /home/data1/isl_mckang/scratch/LMTraj/checkpoint/tokenizer tokenizer
    ```

<br>

**- Multi-GPUs:**
*(e.g. Using two GPUs)*

1. Configure Settings:
    ```shell
    accelerate config
    ```

2. Run:
    ```shell
    accelerate launch main.py
    ```