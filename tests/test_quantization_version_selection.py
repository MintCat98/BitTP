"""
Test to verify that the correct BitLinear implementation is selected
based on the quantization_version parameter.

Tests:
1. naive version -> uses BitLinear from quantization.py
2. cuda version -> uses BitLinearCUDA from bitlinear_cuda.py
3. cached version -> falls back to naive
"""

import os
import sys
import torch
import torch.nn as nn

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.quantization import replace_linear_with_quantization
from utils.bitlinear_cuda import replace_with_bitlinear_cuda, BitLinearCUDA, BITNET_AVAILABLE

# Import BitLinear class from the pip-installed package
try:
    from bitlinear import BitLinear
except ImportError:
    print("⚠ bitlinear package not installed. Install with: pip install bitlinear")
    BitLinear = None


def create_simple_model():
    """Create a simple model with Linear layers for testing.
    
    Note: Dimensions must be divisible by 4 for CUDA int2 packing.
    """
    return nn.Sequential(
        nn.Linear(12, 20),  # Changed from 10 to 12 (divisible by 4)
        nn.ReLU(),
        nn.Linear(20, 12),  # Changed from 10 to 12 (divisible by 4)
    )


def count_layer_types(model):
    """Count the number of each layer type in the model."""
    counts = {
        'Linear': 0,
        'BitLinear': 0,
        'BitLinearCUDA': 0,
    }
    
    for module in model.modules():
        module_type = type(module).__name__
        if module_type in counts:
            counts[module_type] += 1
        elif BitLinear is not None and isinstance(module, BitLinear):
            # Check if it's the base BitLinear (from pip package)
            if type(module).__name__ == 'BitLinear':
                counts['BitLinear'] += 1
    
    return counts


def test_naive_version():
    """Test that naive version uses BitLinear from quantization.py"""
    print("\n" + "="*80)
    print("TEST 1: Naive Version (quantization.py)")
    print("="*80)
    
    model = create_simple_model()
    print(f"Original model layers: {count_layer_types(model)}")
    
    # Apply naive quantization
    model = replace_linear_with_quantization(model, target='both')
    counts = count_layer_types(model)
    print(f"After naive quantization: {counts}")
    
    # Verify
    if BitLinear is not None:
        success = counts['BitLinear'] == 2 and counts['Linear'] == 0 and counts['BitLinearCUDA'] == 0
        
        # Additional verification: check module attributes
        first_linear = None
        for name, module in model.named_modules():
            if isinstance(module, BitLinear) and type(module).__name__ == 'BitLinear':
                first_linear = module
                break
        
        if first_linear is not None:
            # Check if it has the characteristic attributes of pip-installed BitLinear
            has_weight_measure = hasattr(first_linear, 'weight_measure')
            has_activation_measure = hasattr(first_linear, 'activation_measure')
            is_not_cuda = not isinstance(first_linear, BitLinearCUDA)
            
            print(f"\nVerification:")
            print(f"  - Has weight_measure: {has_weight_measure}")
            print(f"  - Has activation_measure: {has_activation_measure}")
            print(f"  - Is NOT BitLinearCUDA: {is_not_cuda}")
            
            success = success and has_weight_measure and has_activation_measure and is_not_cuda
        
        if success:
            print("✅ PASS: Naive version correctly uses BitLinear from quantization.py")
        else:
            print("❌ FAIL: Naive version did not use correct BitLinear implementation")
        
        return success
    else:
        print("⚠️  SKIP: bitlinear package not installed")
        return None


def test_cuda_version():
    """Test that cuda version uses BitLinearCUDA from bitlinear_cuda.py"""
    print("\n" + "="*80)
    print("TEST 2: CUDA Version (bitlinear_cuda.py)")
    print("="*80)
    
    model = create_simple_model()
    print(f"Original model layers: {count_layer_types(model)}")
    
    # Apply CUDA quantization
    model = replace_with_bitlinear_cuda(model, target='both')
    counts = count_layer_types(model)
    print(f"After CUDA quantization: {counts}")
    
    # Verify
    if BITNET_AVAILABLE:
        success = counts['BitLinearCUDA'] == 2 and counts['Linear'] == 0 and counts['BitLinear'] == 0
        
        # Additional verification: check module attributes
        first_linear = None
        for name, module in model.named_modules():
            if isinstance(module, BitLinearCUDA):
                first_linear = module
                break
        
        if first_linear is not None:
            # Check if it has the characteristic attributes of BitLinearCUDA
            has_weight_packed = hasattr(first_linear, 'weight_packed')
            has_weight_scale = hasattr(first_linear, 'weight_scale')
            has_weight_quant = hasattr(first_linear, 'weight_quant')
            has_activation_quant = hasattr(first_linear, 'activation_quant')
            
            print(f"\nVerification:")
            print(f"  - Has weight_packed: {has_weight_packed}")
            print(f"  - Has weight_scale: {has_weight_scale}")
            print(f"  - Has weight_quant: {has_weight_quant}")
            print(f"  - Has activation_quant: {has_activation_quant}")
            
            success = success and has_weight_packed and has_weight_scale and has_weight_quant and has_activation_quant
        
        if success:
            print("✅ PASS: CUDA version correctly uses BitLinearCUDA from bitlinear_cuda.py")
        else:
            print("❌ FAIL: CUDA version did not use correct BitLinearCUDA implementation")
        
        return success
    else:
        print("⚠️  INFO: CUDA kernels not available, falling back to naive")
        # In fallback mode, it should use BitLinear
        if BitLinear is not None:
            success = counts['BitLinear'] == 2 and counts['Linear'] == 0 and counts['BitLinearCUDA'] == 0
            if success:
                print("✅ PASS: CUDA version correctly falls back to BitLinear")
            else:
                print("❌ FAIL: CUDA version fallback did not work correctly")
            return success
        else:
            print("⚠️  SKIP: bitlinear package not installed for fallback")
            return None


def test_version_difference():
    """Test that naive and cuda versions produce different implementations."""
    print("\n" + "="*80)
    print("TEST 3: Naive vs CUDA Difference")
    print("="*80)
    
    # Create two identical models
    model_naive = create_simple_model()
    model_cuda = create_simple_model()
    
    # Apply different quantization versions
    model_naive = replace_linear_with_quantization(model_naive, target='both')
    model_cuda = replace_with_bitlinear_cuda(model_cuda, target='both')
    
    # Get first quantized layer from each model
    first_naive = None
    first_cuda = None
    
    for module in model_naive.modules():
        if BitLinear is not None and isinstance(module, BitLinear) and type(module).__name__ == 'BitLinear':
            first_naive = module
            break
    
    for module in model_cuda.modules():
        if isinstance(module, BitLinearCUDA):
            first_cuda = module
            break
    
    if first_naive is not None and first_cuda is not None:
        # Check that they are different types
        are_different_types = type(first_naive) != type(first_cuda)
        
        # Check attribute differences
        naive_has_weight_packed = hasattr(first_naive, 'weight_packed')
        cuda_has_weight_packed = hasattr(first_cuda, 'weight_packed')
        
        print(f"\nNaive layer type: {type(first_naive).__name__}")
        print(f"CUDA layer type: {type(first_cuda).__name__}")
        print(f"Are different types: {are_different_types}")
        print(f"Naive has weight_packed: {naive_has_weight_packed}")
        print(f"CUDA has weight_packed: {cuda_has_weight_packed}")
        
        success = are_different_types and not naive_has_weight_packed and cuda_has_weight_packed
        
        if success:
            print("✅ PASS: Naive and CUDA implementations are different")
        else:
            print("❌ FAIL: Naive and CUDA implementations are not properly differentiated")
        
        return success
    elif BITNET_AVAILABLE and first_naive is not None and first_cuda is None:
        print("❌ FAIL: CUDA version should have BitLinearCUDA but doesn't")
        return False
    elif not BITNET_AVAILABLE:
        print("⚠️  SKIP: CUDA kernels not available, both use same fallback")
        return None
    else:
        print("⚠️  SKIP: Could not extract layers for comparison")
        return None


def test_forward_pass():
    """Test that both versions can perform forward pass."""
    print("\n" + "="*80)
    print("TEST 4: Forward Pass")
    print("="*80)
    
    # Create test input (changed from 10 to 12 to match model)
    x = torch.randn(4, 12)
    
    try:
        # Test naive version
        model_naive = create_simple_model()
        model_naive = replace_linear_with_quantization(model_naive, target='both')
        model_naive.eval()
        
        with torch.no_grad():
            output_naive = model_naive(x)
        
        print(f"Naive output shape: {output_naive.shape}")
        print(f"Naive output range: [{output_naive.min():.4f}, {output_naive.max():.4f}]")
        naive_success = output_naive.shape == (4, 12) and not torch.isnan(output_naive).any()
        
        # Test CUDA version
        model_cuda = create_simple_model()
        model_cuda = replace_with_bitlinear_cuda(model_cuda, target='both')
        model_cuda.eval()
        
        with torch.no_grad():
            output_cuda = model_cuda(x)
        
        print(f"CUDA output shape: {output_cuda.shape}")
        print(f"CUDA output range: [{output_cuda.min():.4f}, {output_cuda.max():.4f}]")
        cuda_success = output_cuda.shape == (4, 12) and not torch.isnan(output_cuda).any()
        
        if naive_success and cuda_success:
            print("✅ PASS: Both versions can perform forward pass")
            return True
        else:
            print(f"❌ FAIL: Forward pass failed (naive: {naive_success}, cuda: {cuda_success})")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception during forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_target_modes():
    """Test different quantization target modes (both, weight, activation)."""
    print("\n" + "="*80)
    print("TEST 5: Quantization Target Modes")
    print("="*80)
    
    targets = ['both', 'weight', 'activation']
    all_success = True
    
    for target in targets:
        print(f"\n--- Testing target='{target}' ---")
        
        try:
            # Test naive version
            model_naive = create_simple_model()
            model_naive = replace_linear_with_quantization(model_naive, target=target)
            
            # Check that it has BitLinear layers
            first_naive = None
            for module in model_naive.modules():
                if BitLinear is not None and isinstance(module, BitLinear):
                    first_naive = module
                    break
            
            if first_naive is not None:
                # Check quantization settings based on target
                # Note: weight_measure and activation_measure are objects, not strings
                # We need to check their type or string representation
                weight_measure = getattr(first_naive, 'weight_measure', None)
                activation_measure = getattr(first_naive, 'activation_measure', None)
                
                # Convert to string for comparison
                weight_measure_str = str(weight_measure) if weight_measure is not None else None
                activation_measure_str = str(activation_measure) if activation_measure is not None else None
                
                print(f"  Naive - weight_measure: {weight_measure}, activation_measure: {activation_measure}")
                
                if target == 'both':
                    naive_correct = weight_measure is not None and activation_measure is not None
                elif target == 'weight':
                    naive_correct = weight_measure is not None and activation_measure is None
                elif target == 'activation':
                    naive_correct = weight_measure is None and activation_measure is not None
                else:
                    naive_correct = False
            else:
                print(f"  Naive - Could not find BitLinear layer")
                naive_correct = False
            
            # Test CUDA version
            model_cuda = create_simple_model()
            model_cuda = replace_with_bitlinear_cuda(model_cuda, target=target)
            
            # Check that it has BitLinearCUDA layers (or BitLinear if fallback)
            first_cuda = None
            for module in model_cuda.modules():
                if isinstance(module, BitLinearCUDA):
                    first_cuda = module
                    break
            
            if first_cuda is not None:
                # Check quantization settings
                if target == 'both':
                    expected_weight_quant = True
                    expected_activation_quant = True
                elif target == 'weight':
                    expected_weight_quant = True
                    expected_activation_quant = False
                elif target == 'activation':
                    expected_weight_quant = False
                    expected_activation_quant = True
                
                weight_quant = first_cuda.weight_quant
                activation_quant = first_cuda.activation_quant
                
                print(f"  CUDA - weight_quant: {weight_quant}, activation_quant: {activation_quant}")
                
                cuda_correct = (weight_quant == expected_weight_quant and 
                              activation_quant == expected_activation_quant)
            elif not BITNET_AVAILABLE:
                print(f"  CUDA - Fallback to naive (CUDA kernels not available)")
                cuda_correct = naive_correct  # Should be same as naive in fallback
            else:
                print(f"  CUDA - Could not find BitLinearCUDA layer")
                cuda_correct = False
            
            target_success = naive_correct and cuda_correct
            
            if target_success:
                print(f"  ✅ PASS: Target '{target}' works correctly")
            else:
                print(f"  ❌ FAIL: Target '{target}' not configured correctly")
                all_success = False
                
        except Exception as e:
            print(f"  ❌ FAIL: Exception with target '{target}': {e}")
            all_success = False
    
    if all_success:
        print("\n✅ PASS: All target modes work correctly")
    else:
        print("\n❌ FAIL: Some target modes failed")
    
    return all_success


def main():
    """Run all tests."""
    print("="*80)
    print("BitLinear Implementation Selection Test Suite")
    print("="*80)
    
    print(f"\nEnvironment:")
    print(f"  - BitLinear (pip) available: {BitLinear is not None}")
    print(f"  - BitLinearCUDA available: {BITNET_AVAILABLE}")
    print(f"  - PyTorch version: {torch.__version__}")
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    
    results = {}
    
    # Run tests
    results['naive'] = test_naive_version()
    results['cuda'] = test_cuda_version()
    results['difference'] = test_version_difference()
    results['forward'] = test_forward_pass()
    results['targets'] = test_target_modes()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, result in results.items():
        if result is True:
            status = "✅ PASS"
        elif result is False:
            status = "❌ FAIL"
        else:
            status = "⚠️  SKIP"
        print(f"{test_name:20s}: {status}")
    
    # Overall result
    passed = sum(1 for r in results.values() if r is True)
    failed = sum(1 for r in results.values() if r is False)
    skipped = sum(1 for r in results.values() if r is None)
    total = len(results)
    
    print(f"\nTotal: {passed}/{total-skipped} passed, {failed}/{total-skipped} failed, {skipped} skipped")
    
    if failed == 0 and passed > 0:
        print("\n🎉 All tests passed!")
        return 0
    elif failed > 0:
        print(f"\n⚠️  {failed} test(s) failed")
        return 1
    else:
        print("\n⚠️  All tests were skipped (missing dependencies)")
        return 2


if __name__ == "__main__":
    exit(main())
