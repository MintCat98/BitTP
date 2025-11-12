import argparse

import torch

from utils.config import get_exp_config, print_arguments

if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default="./config/config.json", type=str, help="Config file path.")
    parser.add_argument('--dataset', default="eth", type=str, help="Dataset name.", choices=["eth", "hotel", "univ", "zara1", "zara2"])
    parser.add_argument('--tag', default="LMTraj", type=str, help="Personal tag for the model.")
    parser.add_argument('--quantization-target', default='none', type=str, dest='quantization_target',
                       help="Target layers for quantization. 'none' for no quantization, 'both' for weight+activation, 'weight' for weight only, 'activation' for activation only.",
                       choices=['none', 'both', 'weight', 'activation'])
    parser.add_argument('--bitlinear-version', default='naive', type=str, dest='bitlinear_version',
                       help="Quantization implementation version (optional, default: 'naive'). 'naive' for pip-installed BitLinear, 'cuda' for CUDA-accelerated version. Only used when quantization-target is not 'none'.",
                       choices=['naive', 'cuda'])
    parser.add_argument('--test', default=False, action='store_true', help="Evaluation mode.")
    parser.add_argument('--test_ptq_mode', default='none', type=str,
                       help="Specify Post-Training Quantization (PTQ) mode for evaluation. 'none' for no PTQ.",
                       choices=['4bit', '8bit', 'none'])

    # fmt: on
    args = parser.parse_args()

    print("===== Arguments =====")
    print_arguments(vars(args))

    print("===== Configs =====")
    cfg = get_exp_config(args.cfg)
    print_arguments(cfg)

    # Update configs
    cfg.dataset_name = args.dataset
    cfg.checkpoint_name = args.tag
    
    # Configure quantization settings based on quantization-target
    if args.quantization_target != 'none':
        cfg.use_quantization = True
        cfg.quantization_target = args.quantization_target
        # Set version to 'naive' if not specified
        cfg.bitlinear_version = args.bitlinear_version if args.bitlinear_version else 'naive'
    else:
        cfg.use_quantization = False
        cfg.bitlinear_version = None  # Not used when quantization is off

    # Set the PTQ mode for testing/evaluation
    cfg.test_ptq_mode = args.test_ptq_mode
    
    # Determine if we are in evaluation mode.
    # Evaluation is enabled if --test is set, or if --test_ptq_mode specifies a quantization type.
    is_evaluation_mode = args.test or args.test_ptq_mode != 'none'

    if not is_evaluation_mode:
        # Training phase - now uses unified trainval_accelerator
        from model.trainval_accelerator import trainval
        trainval(cfg)
    else:
        # Evaluation phase
        cfg.test_ptq_mode = args.test_ptq_mode
        from model.eval_accelerator import *


        # peak memory initialization
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        test(cfg)

        if torch.cuda.is_available():
            stats = torch.cuda.memory_stats()
            peak_bytes_requirement = stats["allocated_bytes.all.peak"]
            print(
                f"Peak memory requirement: {peak_bytes_requirement / 1024 ** 2:.2f} MB"
            )
