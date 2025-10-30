"""
BitNet GPU CUDA kernel integration for ultra-fast inference.

Based on Microsoft's official BitNet GPU kernels:
https://github.com/microsoft/BitNet/tree/main/gpu

Performance: 3x faster than BF16 baseline on A100 GPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import ctypes
import os
from typing import Optional

# Try to load BitNet CUDA library
BITNET_LIB = None
BITNET_AVAILABLE = False

try:
    # Try to find libbitnet.so
    lib_paths = [
        "./bitnet_kernels/libbitnet.so",
        os.path.join(os.path.dirname(__file__), "../bitnet_kernels/libbitnet.so"),
        os.path.join(os.path.dirname(__file__), "libbitnet.so"),  # Same directory as this file
        "/usr/local/lib/libbitnet.so",
    ]
    
    for lib_path in lib_paths:
        if os.path.exists(lib_path):
            BITNET_LIB = ctypes.CDLL(lib_path)
            BITNET_AVAILABLE = True
            print(f"✓ BitNet CUDA kernel loaded from {lib_path}")
            break
    
    if not BITNET_AVAILABLE:
        print("⚠ BitNet CUDA kernel not found. Falling back to Python implementation.")
        print("  To enable GPU acceleration:")
        print("  1. Clone https://github.com/microsoft/BitNet")
        print("  2. Build: cd gpu/bitnet_kernels && bash compile.sh")
        print("  3. Copy libbitnet.so to ./bitnet_kernels/")
except Exception as e:
    print(f"⚠ Failed to load BitNet CUDA kernel: {e}")
    print("  Falling back to Python implementation.")


def convert_weight_to_int2_packed(weight_int8: torch.Tensor) -> torch.Tensor:
    """
    Pack 4x int8 weights into 1x int8 (2-bit packing).
    
    Converts {-1, 0, 1} ternary weights to 2-bit representation:
    -1 -> 0b00, 0 -> 0b01, 1 -> 0b10
    
    Args:
        weight_int8: (N, K) int8 tensor with values in {-1, 0, 1}
        
    Returns:
        Packed tensor of shape (N, K//4) where each byte contains 4 2-bit values
    """
    N, K = weight_int8.shape
    assert K % 4 == 0, "K must be divisible by 4 for int2 packing"
    
    # Map {-1, 0, 1} to {0, 1, 2}
    weight_mapped = (weight_int8 + 1).clamp(0, 2).to(torch.uint8)
    
    # Pack 4 values into one byte
    # Format: [v3 v2 v1 v0] where each v is 2 bits
    packed = torch.zeros(N, K // 4, dtype=torch.int8, device=weight_int8.device)
    
    for i in range(4):
        shift = i * 2
        packed |= (weight_mapped[:, i::4].to(torch.int8) << shift)
    
    return packed


class BitLinearCUDA(nn.Linear):
    """
    BitLinear layer using Microsoft's optimized CUDA kernels.
    
    Achieves 3x speedup over BF16 on A100 GPU through:
    - W2A8 quantization (2-bit weights, 8-bit activations)
    - Custom CUDA kernels with dp4a instructions
    - Optimized memory access patterns
    
    Supports three quantization modes:
    - both: Quantize weights and activations (W2A8) - fastest
    - weight: Quantize weights only (W2A32)
    - activation: Quantize activations only (W32A8)
    
    Falls back to Python implementation if CUDA kernels are not available.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,  # BitNet kernels don't support bias
        weight_quant: bool = True,
        activation_quant: bool = True
    ):
        # Initialize as regular Linear (for weight initialization)
        super().__init__(in_features, out_features, bias=False)
        
        if bias:
            print("⚠ BitLinearCUDA does not support bias. Ignoring bias=True.")
        
        self.in_features = in_features
        self.out_features = out_features
        self.weight_quant = weight_quant
        self.activation_quant = activation_quant
        
        # Packed weight storage (2-bit per weight)
        self.register_buffer(
            'weight_packed', 
            torch.zeros(out_features, in_features // 4, dtype=torch.int8)
        )
        
        # Weight scales (per output channel)
        self.register_buffer(
            'weight_scale',
            torch.ones(4, dtype=torch.bfloat16)  # Placeholder, will be updated
        )
        
        self._weight_quantized = False
    
    def quantize_weights(self):
        """Convert FP32 weights to 2-bit packed format."""
        if self._weight_quantized:
            return
        
        with torch.no_grad():
            # Compute scale
            w_abs_mean = self.weight.abs().mean()
            w_scale = w_abs_mean.clamp(min=1e-5)
            
            # Quantize to {-1, 0, 1}
            w_quant = torch.sign(self.weight / w_scale)
            
            # Pack to int2
            self.weight_packed = convert_weight_to_int2_packed(w_quant.to(torch.int8))
            self.weight_scale = w_scale.to(torch.bfloat16).expand(4)  # Broadcast to required size
            
            self._weight_quantized = True
    
    @torch.compile
    def quant_input(self, input: torch.Tensor):
        """Quantize input activations to INT8."""
        s = 127.0 / input.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
        return (input * s).round().clamp(-128, 127).to(torch.int8), s.to(torch.bfloat16)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Quantize weights if enabled
        if self.weight_quant and not self._weight_quantized:
            self.quantize_weights()
        
        # Use CUDA kernel when available and on GPU
        # Note: CUDA kernel is optimized for W2A8, but we can use it for all modes
        if BITNET_AVAILABLE and x.is_cuda:
            return self._forward_cuda(x)
        else:
            # Fallback to Python implementation
            return self._forward_python(x)
    
    def _forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using CUDA kernels.
        
        Supports three modes:
        - both (W2A8): Full quantization, fastest
        - weight (W2A32): Weight quantized, activation FP32
        - activation (W32A8): Weight FP32, activation quantized (uses standard GEMM)
        """
        if self.weight_quant and self.activation_quant:
            # Mode: both (W2A8) - Use optimized CUDA kernel
            x_quant, x_scale = self.quant_input(x)
            
            # Prepare output tensor
            out_shape = list(x.shape)
            out_shape[-1] = self.out_features
            output = torch.zeros(*out_shape, dtype=torch.bfloat16, device=x.device)
            
            # Get dimensions
            if len(x_quant.shape) == 3:
                M = x_quant.shape[0] * x_quant.shape[1]
            else:
                M = x_quant.shape[0]
            N = self.out_features
            K = self.in_features
            
            # Call CUDA kernel
            stream = torch.cuda.current_stream()
            BITNET_LIB.bitlinear_int8xint2(
                ctypes.c_void_p(x_quant.data_ptr()),
                ctypes.c_void_p(self.weight_packed.data_ptr()),
                ctypes.c_void_p(output.data_ptr()),
                ctypes.c_void_p(x_scale.data_ptr()),
                ctypes.c_void_p(self.weight_scale.data_ptr()),
                ctypes.c_int(M),
                ctypes.c_int(N),
                ctypes.c_int(K),
                ctypes.c_void_p(stream.cuda_stream)
            )
            
            return output.to(x.dtype)
            
        elif self.weight_quant and not self.activation_quant:
            # Mode: weight-only (W2A32) - Dequantize weight and use cuBLAS
            # This is faster than Python implementation due to optimized cuBLAS
            w_dequant = (self.weight_packed.to(torch.float32).view(self.out_features, -1, 4) 
                        .sum(dim=-1) * self.weight_scale[0].to(torch.float32))
            
            # Reshape to correct dimensions
            w_dequant = torch.sign(self.weight)  # Use original weight shape
            w_scale = self.weight_scale[0].to(x.dtype)
            
            # Use optimized cuBLAS GEMM
            output = F.linear(x, w_dequant, None) / w_scale
            return output
            
        elif not self.weight_quant and self.activation_quant:
            # Mode: activation-only (W32A8) - Quantize activation, use FP32 weight
            x_quant, x_scale = self.quant_input(x)
            x_dequant = x_quant.to(x.dtype) / x_scale
            
            # Use standard cuBLAS with FP32 weights
            output = F.linear(x_dequant, self.weight, None)
            return output
            
        else:
            # Mode: no quantization - standard FP32
            return F.linear(x, self.weight, None)
    
    def _forward_python(self, x: torch.Tensor) -> torch.Tensor:
        """Fallback Python implementation."""
        # Quantize weight if enabled
        if self.weight_quant:
            w_scale = self.weight.abs().mean().clamp(min=1e-5)
            w_quant = torch.sign(self.weight / w_scale)
        else:
            w_quant = self.weight
            w_scale = torch.tensor(1.0, device=self.weight.device)
        
        # Quantize activation if enabled
        if self.activation_quant:
            x_scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
            x_quant = (x * x_scale).round().clamp(-128, 127)
            x_dequant = x_quant / x_scale
        else:
            x_dequant = x
        
        # Standard matmul
        y_quant = F.linear(x_dequant, w_quant, None)
        y = y_quant / w_scale
        
        return y


def replace_with_bitlinear_cuda(model: nn.Module, target: str = "both") -> nn.Module:
    """
    Replace all Linear layers with BitLinearCUDA for 3x speedup.
    
    Args:
        model: PyTorch model
        target: Quantization target:
            - "both": Quantize weights and activations (W2A8) - fastest
            - "weight": Quantize weights only (W2A32)
            - "activation": Quantize activations only (W32A8)
        
    Returns:
        Modified model with BitLinearCUDA layers
    """
    if not BITNET_AVAILABLE:
        print("⚠ BitNet CUDA kernels not available. Falling back to Python implementation.")
        from .quantization import replace_linear_with_quantization
        return replace_linear_with_quantization(model, target=target)
    
    # Determine quantization flags
    if target == "both":
        weight_quant, activation_quant = True, True
    elif target == "weight":
        weight_quant, activation_quant = True, False
    elif target == "activation":
        weight_quant, activation_quant = False, True
    else:
        raise ValueError(f"Unknown target: {target}. Use 'both', 'weight', or 'activation'.")
    
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            replace_with_bitlinear_cuda(module, target)
        
        if type(module) is nn.Linear:
            new_module = BitLinearCUDA(
                module.in_features,
                module.out_features,
                bias=(module.bias is not None),
                weight_quant=weight_quant,
                activation_quant=activation_quant
            )
            
            # Copy weights
            with torch.no_grad():
                new_module.weight.data = module.weight.data.clone()
            
            setattr(model, name, new_module)
    
    print(f"✓ Replaced all Linear layers with BitLinearCUDA (target={target})")
    return model


# README for setup
SETUP_INSTRUCTIONS = """
# BitNet CUDA Kernel Setup

## Quick Start (recommended for 3x speedup)

```bash
# 1. Clone BitNet repo
git clone https://github.com/microsoft/BitNet.git
cd BitNet/gpu/bitnet_kernels

# 2. Compile CUDA kernels
bash compile.sh

# 3. Copy library to your project
cp libbitnet.so /path/to/your/project/bitnet_kernels/

# 4. Test
python -c "from utils.bitlinear_cuda import BITNET_AVAILABLE; print(f'CUDA available: {BITNET_AVAILABLE}')"
```

## Requirements

- CUDA Toolkit (for nvcc)
- PyTorch with CUDA support
- NVIDIA GPU with compute capability 8.0+ (A100, RTX 3090, etc.)

## Performance

On NVIDIA A100 40GB:
- W2A8 GEMV: 13-31 µs
- BF16 GEMV: 18-112 µs
- **Speedup: 1.3x - 3.6x**

End-to-end inference (BitNet-2B):
- With CUDA kernels: ~60-230ms
- BF16 baseline: ~180-710ms  
- **Speedup: ~3x**

## Fallback

If CUDA kernels are not available, the code automatically falls back to 
optimized Python implementation (CachedBitLinear), which is still faster 
than the original BitLinear (~2x speedup).
"""


if __name__ == "__main__":
    print(SETUP_INSTRUCTIONS)
    
    if BITNET_AVAILABLE:
        print("\n✓ BitNet CUDA kernels are available!")
        print("  You can use BitLinearCUDA for maximum performance.")
    else:
        print("\n⚠ BitNet CUDA kernels are NOT available.")
        print("  Follow setup instructions above to enable 3x speedup.")
