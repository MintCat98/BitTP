This directory is an implementation based on [bitnet_kernels](https://github.com/microsoft/BitNet/tree/main/gpu/bitnet_kernels).


bash```
# (Recommended) Create a new conda environment
conda create --name bitnet-gpu "python<3.13"
conda activate bitnet-gpu

# Install dependencies
pip install -r requirements.txt

# Build the kernel
cd bitnet_kernels
bash compile.sh
cd ..

# Run performance tests
python test.py
```