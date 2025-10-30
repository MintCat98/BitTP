#!/bin/bash

# BitNet CUDA Kernel Setup Script
# This script downloads and compiles Microsoft's official BitNet CUDA kernels
# for 3x faster inference compared to BF16 baseline.

set -e

echo "======================================================================"
echo "BitNet CUDA Kernel Setup"
echo "======================================================================"
echo ""

# Check CUDA availability
if ! command -v nvcc &> /dev/null; then
    echo "❌ ERROR: nvcc not found. Please install CUDA Toolkit first."
    echo "  Visit: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

echo "✓ CUDA Toolkit found: $(nvcc --version | grep release)"
echo ""

# Create workspace
TEMP_DIR=$(mktemp -d)
echo "Working directory: $TEMP_DIR"
cd $TEMP_DIR

# Clone BitNet repo
echo ""
echo "[1/4] Cloning Microsoft BitNet repository..."
git clone --depth 1 https://github.com/microsoft/BitNet.git
cd BitNet/gpu/bitnet_kernels

# Compile CUDA kernels
echo ""
echo "[2/4] Compiling CUDA kernels..."
echo "  This may take a few minutes..."
bash compile.sh

# Check compilation success
if [ ! -f "libbitnet.so" ]; then
    echo "❌ ERROR: Compilation failed. libbitnet.so not found."
    exit 1
fi

echo "✓ Compilation successful!"

# Copy to project
PROJECT_ROOT="$(cd $(dirname $0)/..; pwd)"
KERNEL_DIR="$PROJECT_ROOT/bitnet_kernels"

echo ""
echo "[3/4] Installing to project..."
mkdir -p "$KERNEL_DIR"
cp libbitnet.so "$KERNEL_DIR/"
echo "✓ Installed to $KERNEL_DIR/libbitnet.so"

# Verify installation
echo ""
echo "[4/4] Verifying installation..."
cd "$PROJECT_ROOT"

python3 << EOF
try:
    from utils.bitlinear_cuda import BITNET_AVAILABLE
    if BITNET_AVAILABLE:
        print("✓ BitNet CUDA kernels loaded successfully!")
        print("")
        print("Performance:")
        print("  - Expected speedup: 3x vs BF16 baseline")
        print("  - Supported: W2A8 (2-bit weights, 8-bit activations)")
        print("  - GPU: NVIDIA A100, RTX 3090, RTX 4090, etc.")
    else:
        print("❌ CUDA kernels not loaded. Check installation.")
        exit(1)
except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "======================================================================"
    echo "✅ Setup Complete!"
    echo "======================================================================"
    echo ""
    echo "Next steps:"
    echo "  1. Update quantization.py to use BitLinearCUDA:"
    echo "     from utils.bitlinear_cuda import replace_with_bitlinear_cuda"
    echo ""
    echo "  2. Run inference with CUDA acceleration:"
    echo "     model = replace_with_bitlinear_cuda(model)"
    echo ""
    echo "  3. Enjoy 3x faster inference! 🚀"
    echo ""
    
    # Cleanup
    rm -rf "$TEMP_DIR"
else
    echo ""
    echo "❌ Setup failed. Please check errors above."
    exit 1
fi
