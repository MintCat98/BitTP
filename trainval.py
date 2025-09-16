import argparse

import torch

from utils.config import get_exp_config, print_arguments

if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default="./config/config.json", type=str, help="Config file path.")
    parser.add_argument('--dataset', default="eth", type=str, help="Dataset name.", choices=["eth", "hotel", "univ", "zara1", "zara2"])
    parser.add_argument('--tag', default="LMTraj", type=str, help="Personal tag for the model.")
    parser.add_argument('--bitlinear', default=False, action='store_true', help="Use T5-BitLinear model.")
    parser.add_argument('--test', default=False, action='store_true', help="Evaluation mode.")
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

    if not args.test:
        # Training phase
        if not args.bitlinear:
            from model.trainval_accelerator import *  # TODO: integrate two files
        else:
            from model.trainval_accelerator_bitlinear import *

        trainval(cfg)

    else:
        # Evaluation phase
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
