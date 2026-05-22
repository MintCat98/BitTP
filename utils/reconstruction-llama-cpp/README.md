# Hugging Face to GGUF Converter

This directory contains a tool to convert the Hugging Face model into a GGUF format.

## Usage
```bash
utils/reconstruction-llama-cpp/convert_hf_to_gguf.py <input_model_dir> --outfile <path/to/output.gguf>
```

### Project Example
```bash
# convert t5-small-weight-eth model
python3 utils/reconstruction-llama-cpp/convert_hf_to_gguf.py \
    checkpoint/results/eth\(128\)/t5-small-weight-eth-pixel_20251110_044402 \
    --outfile t5-small-weight-eth.gguf
```
