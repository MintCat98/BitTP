# reconstuction-quantize

Build directory minimized for `llama-quantize`.

## 1) Build

Run the following on the project route.

```bash
cmake -S utils/reconstruction-quantize -B utils/recontization-quantize/build -G "Unix Makefiles"
cmake --build utils/reconstruction-quantize/build --target llama-quantize -j4
```

After building, the executable will be located at:

```bash
utils/reconstruction-quantize/build/bin/llama-quantize
```

## 2) Usage

Help:

```bash
utils/reconstruction-quantize/build/bin/llama-quantize --help
```

Basic usage:

```bash
utils/reconstruction-quantize/build/bin/llama-quantize <model_path/input.gguf> <model_path/output.gguf> <TYPE>
```

Example:

```bash
utils/reconstruction-quantize/build/bin/llama-quantize model-f16.gguf model-q4k.gguf Q4_K_M
```

### Project Example

Quantization commands used in this project:

```bash
# Quantize t5-small-weight-eth model
utils/reconstruction-quantize/build/bin/llama-quantize \
    t5-small-weight-eth.gguf \
    t5-small-weight-eth_Q1.gguf \
    tq1_0
```
