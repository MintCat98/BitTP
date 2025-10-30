#!/usr/bin/env python3
"""
Test BitLinearCUDA with three quantization modes: both, weight, activation.

This script verifies:
1. Correct initialization with each quantization mode
2. Forward pass functionality (CUDA and Python fallback)
3. Output consistency and numerical stability
4. Model-level replacement with replace_with_bitlinear_cuda()
"""

import sys
import os
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.bitlinear_cuda import BitLinearCUDA, replace_with_bitlinear_cuda, BITNET_AVAILABLE
from transformers import T5Config, T5ForConditionalGeneration


def test_bitlinear_cuda_initialization():
    """Test BitLinearCUDA initialization with different modes."""
    print("=" * 70)
    print("Test 1: BitLinearCUDA Initialization")
    print("=" * 70)
    
    in_features, out_features = 128, 256
    
    # Test 1: Both quantization
    layer_both = BitLinearCUDA(in_features, out_features, weight_quant=True, activation_quant=True)
    assert layer_both.weight_quant == True
    assert layer_both.activation_quant == True
    print("PASS: Both quantization mode initialized")
    
    # Test 2: Weight only
    layer_weight = BitLinearCUDA(in_features, out_features, weight_quant=True, activation_quant=False)
    assert layer_weight.weight_quant == True
    assert layer_weight.activation_quant == False
    print("PASS: Weight-only quantization mode initialized")
    
    # Test 3: Activation only
    layer_activation = BitLinearCUDA(in_features, out_features, weight_quant=False, activation_quant=True)
    assert layer_activation.weight_quant == False
    assert layer_activation.activation_quant == True
    print("PASS: Activation-only quantization mode initialized")
    
    print()


def test_bitlinear_cuda_forward():
    """Test forward pass with different quantization modes."""
    print("=" * 70)
    print("Test 2: Forward Pass")
    print("=" * 70)
    
    batch_size, seq_len, in_features, out_features = 2, 16, 128, 256
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    x = torch.randn(batch_size, seq_len, in_features).to(device)
    
    modes = [
        ("both", True, True),
        ("weight", True, False),
        ("activation", False, True),
    ]
    
    for mode_name, weight_quant, activation_quant in modes:
        layer = BitLinearCUDA(
            in_features, 
            out_features,
            weight_quant=weight_quant,
            activation_quant=activation_quant
        ).to(device)
        
        layer.eval()
        
        with torch.no_grad():
            output = layer(x)
        
        # Check output shape
        assert output.shape == (batch_size, seq_len, out_features), \
            f"Output shape mismatch for mode={mode_name}"
        
        # Check for NaN/Inf
        assert not torch.isnan(output).any(), \
            f"NaN detected in output for mode={mode_name}"
        assert not torch.isinf(output).any(), \
            f"Inf detected in output for mode={mode_name}"
        
        print(f"PASS: Forward pass with mode={mode_name}")
        print(f"      Output shape: {output.shape}")
        print(f"      Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    print()


def test_quantization_effects():
    """Test that quantization actually affects the output."""
    print("=" * 70)
    print("Test 3: Quantization Effects")
    print("=" * 70)
    
    batch_size, seq_len, in_features, out_features = 2, 16, 128, 256
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    x = torch.randn(batch_size, seq_len, in_features).to(device)
    
    # Create base layer
    base_layer = BitLinearCUDA(
        in_features, 
        out_features,
        weight_quant=False,
        activation_quant=False
    ).to(device)
    base_layer.eval()
    
    # Create quantized layers with same weights
    layer_both = BitLinearCUDA(
        in_features, 
        out_features,
        weight_quant=True,
        activation_quant=True
    ).to(device)
    layer_both.weight.data = base_layer.weight.data.clone()
    layer_both.eval()
    
    layer_weight = BitLinearCUDA(
        in_features, 
        out_features,
        weight_quant=True,
        activation_quant=False
    ).to(device)
    layer_weight.weight.data = base_layer.weight.data.clone()
    layer_weight.eval()
    
    with torch.no_grad():
        out_base = base_layer(x)
        out_both = layer_both(x)
        out_weight = layer_weight(x)
    
    # Outputs should be different due to quantization
    diff_both = (out_base - out_both).abs().mean().item()
    diff_weight = (out_base - out_weight).abs().mean().item()
    
    print(f"Base vs Both quantization: Mean abs diff = {diff_both:.6f}")
    print(f"Base vs Weight quantization: Mean abs diff = {diff_weight:.6f}")
    
    # Both quantization should differ from base
    assert diff_both > 1e-6, "Both quantization has no effect"
    print("PASS: Both quantization affects output")
    
    # Weight quantization should differ from base
    assert diff_weight > 1e-6, "Weight quantization has no effect"
    print("PASS: Weight quantization affects output")
    
    # Both should differ more than weight-only (due to additional activation quantization)
    if diff_both > diff_weight:
        print("PASS: Both quantization has larger effect than weight-only")
    
    print()


def test_model_replacement():
    """Test replace_with_bitlinear_cuda() on a small T5 model."""
    print("=" * 70)
    print("Test 4: Model Replacement")
    print("=" * 70)
    
    # Create small T5 model
    config = T5Config(
        vocab_size=1000,
        d_model=128,
        d_ff=256,
        num_layers=2,
        num_heads=4,
    )
    
    targets = ["both", "weight", "activation"]
    
    for target in targets:
        model = T5ForConditionalGeneration(config)
        
        # Count original Linear layers
        original_linear_count = sum(1 for m in model.modules() if type(m) is nn.Linear)
        
        # Replace with BitLinearCUDA
        model = replace_with_bitlinear_cuda(model, target=target)
        
        # Count BitLinearCUDA layers
        cuda_count = sum(1 for m in model.modules() if isinstance(m, BitLinearCUDA))
        remaining_linear = sum(1 for m in model.modules() if type(m) is nn.Linear)
        
        print(f"Target: {target}")
        print(f"  Original Linear layers: {original_linear_count}")
        print(f"  BitLinearCUDA layers: {cuda_count}")
        print(f"  Remaining Linear layers: {remaining_linear}")
        
        # Verify replacement
        assert cuda_count > 0, f"No BitLinearCUDA layers created for target={target}"
        
        # Test forward pass
        model.eval()
        input_ids = torch.randint(0, 1000, (1, 10))
        
        with torch.no_grad():
            outputs = model(input_ids, decoder_input_ids=input_ids)
        
        # Check output
        assert outputs.logits.shape == (1, 10, 1000), \
            f"Output shape mismatch for target={target}"
        assert not torch.isnan(outputs.logits).any(), \
            f"NaN in output for target={target}"
        
        print(f"  PASS: Forward pass successful")
        print()


def test_cuda_availability():
    """Test CUDA kernel availability and fallback."""
    print("=" * 70)
    print("Test 5: CUDA Availability")
    print("=" * 70)
    
    if BITNET_AVAILABLE:
        print("BitNet CUDA kernels: AVAILABLE")
        print("CUDA forward path will be used on GPU")
    else:
        print("BitNet CUDA kernels: NOT AVAILABLE")
        print("Python fallback will be used")
    
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
    else:
        print("CUDA device: Not available (CPU only)")
    
    print()


def main():
    """Run all tests."""
    print("\n")
    print("BitLinearCUDA Test Suite")
    print("=" * 70)
    print()
    
    try:
        test_cuda_availability()
        test_bitlinear_cuda_initialization()
        test_bitlinear_cuda_forward()
        test_quantization_effects()
        test_model_replacement()
        
        print("=" * 70)
        print("All tests passed successfully")
        print("=" * 70)
        print()
        return 0
        
    except AssertionError as e:
        print()
        print("=" * 70)
        print(f"TEST FAILED: {e}")
        print("=" * 70)
        print()
        return 1
    
    except Exception as e:
        print()
        print("=" * 70)
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 70)
        print()
        return 1


if __name__ == "__main__":
    exit(main())
