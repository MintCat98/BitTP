"""
Quantization utilities for neural network models.

This module provides functions to replace linear layers with quantized versions,
particularly BitLinear layers with various configurations.
"""

import json
import os
import torch
import torch.nn as nn
from typing import Optional
from bitlinear import BitLinear


def replace_linear_with_quantization_both(model):
    """Replace nn.Linear layers with BitLinear layers (both weight and activation quantization).
    
    Args:
        model (torch.nn.Module): The model in which to replace nn.Linear layers.
        
    Returns:
        torch.nn.Module: The modified model with nn.Linear layers replaced by BitLinear layers.
    """
    return _replace_linear_base(model, weight_measure="AbsMean", activation_measure="AbsMax")


def replace_linear_with_quantization_weight(model):
    """Replace nn.Linear layers with BitLinear layers (weight quantization only).
    
    Args:
        model (torch.nn.Module): The model in which to replace nn.Linear layers.
        
    Returns:
        torch.nn.Module: The modified model with nn.Linear layers replaced by BitLinear layers.
    """
    return _replace_linear_base(model, weight_measure="AbsMean", activation_measure=None)


def replace_linear_with_quantization_activation(model):
    """Replace nn.Linear layers with BitLinear layers (activation quantization only).
    
    Args:
        model (torch.nn.Module): The model in which to replace nn.Linear layers.
        
    Returns:
        torch.nn.Module: The modified model with nn.Linear layers replaced by BitLinear layers.
    """
    return _replace_linear_base(model, weight_measure=None, activation_measure="AbsMax")


def _replace_linear_base(model, weight_measure: Optional[str] = "AbsMean", activation_measure: Optional[str] = "AbsMax"):
    """Base implementation for BitLinear replacement.
    
    This function recursively traverses the module tree of the given model. When it encounters
    a torch.nn.Linear layer, it replaces it with a BitLinear layer that has the same
    in_features and out_features. The weights and biases from the original nn.Linear layer
    are copied to the new BitLinear layer to serve as initial values before any potential
    binarization or custom initialization within BitLinear takes place.
    
    Args:
        model (torch.nn.Module): The model in which to replace nn.Linear layers.
        weight_measure (Optional[str]): Weight measurement method for BitLinear. None to disable.
        activation_measure (Optional[str]): Activation measurement method for BitLinear. None to disable.
        
    Returns:
        torch.nn.Module: The modified model with nn.Linear layers replaced by BitLinear layers.
    """
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            _replace_linear_base(module, weight_measure, activation_measure)
        
        # Use type check to avoid replacing already replaced layers
        # since BitLinear inherits from nn.Linear
        if type(module) is nn.Linear:
            in_features = module.in_features
            out_features = module.out_features

            # Set up BitLinear parameters - use defaults when not None
            bitlinear_kwargs = {
                "in_features": in_features,
                "out_features": out_features,
                "bias": (module.bias is not None)
            }
            
            # Always add measure parameters, even if None (to override BitLinear defaults)
            bitlinear_kwargs["weight_measure"] = weight_measure
            bitlinear_kwargs["activation_measure"] = activation_measure

            # Create a new BitLinear module
            new_module = BitLinear(**bitlinear_kwargs)

            # Copy existing weights (for BitLinear initialization)
            with torch.no_grad():
                new_module.weight.data = module.weight.data.clone()
                if module.bias is not None:
                    new_module.bias.data = module.bias.data.clone()
            
            setattr(model, name, new_module)
    
    return model


def replace_linear_with_quantization(model, target: str = "both"):
    """Main entry point for quantization.
    
    Args:
        model (torch.nn.Module): The model to apply quantization to.
        target (str): The target for quantization. Available options:
            - "both": Both weight and activation quantization
            - "weight": Weight quantization only
            - "activation": Activation quantization only
            
    Returns:
        torch.nn.Module: The quantized model.
        
    Raises:
        ValueError: If target is not supported.
    """
    quantization_methods = {
        "both": replace_linear_with_quantization_both,
        "weight": replace_linear_with_quantization_weight,
        "activation": replace_linear_with_quantization_activation,
    }
    
    if target not in quantization_methods:
        available_targets = list(quantization_methods.keys())
        raise ValueError(f"Unknown quantization target: {target}. Available targets: {available_targets}")
    
    return quantization_methods[target](model)


def save_quantization_config(checkpoint_path: str, use_quantization: bool, quantization_target: str = "both", quantization_version: str = "naive"):
    """Save quantization configuration to checkpoint directory.
    
    Args:
        checkpoint_path (str): Path to the checkpoint directory.
        use_quantization (bool): Whether quantization was used.
        quantization_target (str): The quantization target used.
        quantization_version (str): The quantization version used ('naive', 'cuda', or 'cached').
    """
    config = {
        "use_quantization": use_quantization,
        "quantization_target": quantization_target if use_quantization else None,
        "quantization_version": quantization_version if use_quantization else None,
    }
    
    config_file = os.path.join(checkpoint_path, "quantization_config.json")
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Quantization config saved to {config_file}")


def load_quantization_config(checkpoint_path: str):
    """Load quantization configuration from checkpoint directory.
    
    Args:
        checkpoint_path (str): Path to the checkpoint directory.
        
    Returns:
        dict: Dictionary containing use_quantization and quantization_target.
              Returns None if config file doesn't exist.
    """
    config_file = os.path.join(checkpoint_path, "quantization_config.json")
    
    if not os.path.exists(config_file):
        print(f"Quantization config not found at {config_file}")
        return None
    
    with open(config_file, "r") as f:
        config = json.load(f)
    
    print(f"Loaded quantization config: {config}")
    return config


def save_quantized_model_pytorch(model, checkpoint_path: str, use_quantization: bool, quantization_target: str = "both"):
    """Save quantized model in PyTorch format (preserves BitLinear architecture).
    
    This saves the model with BitLinear layers intact, allowing fast loading without re-conversion.
    
    Args:
        model: The model to save (should have BitLinear layers if quantized).
        checkpoint_path (str): Path to the checkpoint directory.
        use_quantization (bool): Whether the model uses quantization.
        quantization_target (str): The quantization target used.
    """
    pytorch_model_path = os.path.join(checkpoint_path, "pytorch_model_quantized.pt")
    
    checkpoint_data = {
        'model_state_dict': model.state_dict(),
        'quantization_config': {
            'use_quantization': use_quantization,
            'quantization_target': quantization_target if use_quantization else None,
        }
    }
    
    torch.save(checkpoint_data, pytorch_model_path)
    print(f"PyTorch quantized model saved to {pytorch_model_path}")


def load_quantized_model_pytorch(model, checkpoint_path: str):
    """Load quantized model from PyTorch format (fast, preserves BitLinear architecture).
    
    Args:
        model: The model to load weights into (should already have BitLinear architecture).
        checkpoint_path (str): Path to the checkpoint directory.
        
    Returns:
        model: Model with loaded weights, or None if PyTorch checkpoint doesn't exist.
        dict: Quantization config, or None if PyTorch checkpoint doesn't exist.
    """
    pytorch_model_path = os.path.join(checkpoint_path, "pytorch_model_quantized.pt")
    
    if not os.path.exists(pytorch_model_path):
        print(f"PyTorch quantized model not found at {pytorch_model_path}")
        return None, None
    
    print(f"Loading PyTorch quantized model from {pytorch_model_path}")
    checkpoint_data = torch.load(pytorch_model_path, map_location='cpu')
    
    model.load_state_dict(checkpoint_data['model_state_dict'])
    quantization_config = checkpoint_data.get('quantization_config', None)
    
    print(f"PyTorch quantized model loaded with config: {quantization_config}")
    return model, quantization_config