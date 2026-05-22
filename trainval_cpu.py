import argparse

import torch

from utils.config import get_exp_config, print_arguments


def _process_unique_bytes(process, psutil_module):
    """Return per-process unique-like memory in bytes and the metric name.

    Priority: PSS -> USS -> RSS (fallback).
    """
    try:
        full = process.memory_full_info()
        pss = getattr(full, "pss", None)
        if pss is not None:
            return int(pss), "PSS"
        uss = getattr(full, "uss", None)
        if uss is not None:
            return int(uss), "USS"
    except (psutil_module.Error, ProcessLookupError, AttributeError):
        pass

    try:
        return int(process.memory_info().rss), "RSS"
    except (psutil_module.Error, ProcessLookupError):
        return 0, "RSS"


def _collect_tree_rss_bytes(process, psutil_module):
    """Return RSS bytes for this process and all alive descendants."""
    rss = 0
    try:
        procs = [process] + process.children(recursive=True)
    except (psutil_module.Error, ProcessLookupError):
        procs = [process]

    for proc in procs:
        try:
            rss += proc.memory_info().rss
        except (psutil_module.Error, ProcessLookupError):
            continue

    return rss


def _collect_tree_unique_bytes(process, psutil_module):
    """Return unique-like memory bytes for process tree and metric label."""
    total = 0
    mode_counts = {"PSS": 0, "USS": 0, "RSS": 0}
    try:
        procs = [process] + process.children(recursive=True)
    except (psutil_module.Error, ProcessLookupError):
        procs = [process]

    for proc in procs:
        unique_bytes, mode = _process_unique_bytes(proc, psutil_module)
        total += unique_bytes
        mode_counts[mode] = mode_counts.get(mode, 0) + 1

    active_modes = [m for m, c in mode_counts.items() if c > 0]
    if not active_modes:
        return total, "RSS"
    if len(active_modes) == 1:
        return total, active_modes[0]

    # Prefer the strongest available metric as primary label.
    for primary in ("PSS", "USS", "RSS"):
        if primary in active_modes:
            return total, f"{primary}+fallback"
    return total, "RSS"


if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default="./config/cofig.json", type=str, help="Config file path.")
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
    parser.add_argument('--model', default=None, type=str,
                       help="GGUF model file path for llama_cpp inference (optional).")
    parser.add_argument('--gguf-tokenizer-path', default=None, type=str, dest='gguf_tokenizer_path',
                       help="Tokenizer directory to use with GGUF inference ids: mode. "
                            "If omitted, falls back to checkpoint_path/checkpoint_name.")

    # fmt: on
    args = parser.parse_args()

    print("===== Arguments =====")
    print_arguments(vars(args))

    print("===== Configs =====")
    cfg = get_exp_config(args.cfg)
    print_arguments(cfg)

    # Update configs
    cfg.gguf_model_path = args.model
    cfg.gguf_tokenizer_path = args.gguf_tokenizer_path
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
        # Training phase - now uses unified trainval_accelerator_cpu
        from model.trainval_accelerator_cpu import trainval
        trainval(cfg)
    else:
        # Evaluation phase
        cfg.test_ptq_mode = args.test_ptq_mode
        from model.eval_accelerator_cpu import *
        import os as _os
        import psutil
        import threading
        import time as _time


        # peak memory initialization
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        _process = psutil.Process(_os.getpid())
        _sample_interval_s = 0.02
        _mem_stats = {
            "peak_self_rss": 0,
            "peak_tree_rss": 0,
            "peak_self_unique": 0,
            "peak_tree_unique": 0,
            "self_unique_mode": "RSS",
            "tree_unique_mode": "RSS",
        }
        _stop_sampling = threading.Event()

        def _sample_cpu_memory_peak():
            while not _stop_sampling.is_set():
                try:
                    self_rss = _process.memory_info().rss
                except (psutil.Error, ProcessLookupError):
                    self_rss = 0

                tree_rss = _collect_tree_rss_bytes(_process, psutil)
                self_unique, self_unique_mode = _process_unique_bytes(_process, psutil)
                tree_unique, tree_unique_mode = _collect_tree_unique_bytes(_process, psutil)
                if self_rss > _mem_stats["peak_self_rss"]:
                    _mem_stats["peak_self_rss"] = self_rss
                if tree_rss > _mem_stats["peak_tree_rss"]:
                    _mem_stats["peak_tree_rss"] = tree_rss
                if self_unique > _mem_stats["peak_self_unique"]:
                    _mem_stats["peak_self_unique"] = self_unique
                    _mem_stats["self_unique_mode"] = self_unique_mode
                if tree_unique > _mem_stats["peak_tree_unique"]:
                    _mem_stats["peak_tree_unique"] = tree_unique
                    _mem_stats["tree_unique_mode"] = tree_unique_mode

                _time.sleep(_sample_interval_s)

            # final sample right before thread exits
            try:
                self_rss = _process.memory_info().rss
            except (psutil.Error, ProcessLookupError):
                self_rss = 0
            tree_rss = _collect_tree_rss_bytes(_process, psutil)
            self_unique, self_unique_mode = _process_unique_bytes(_process, psutil)
            tree_unique, tree_unique_mode = _collect_tree_unique_bytes(_process, psutil)
            if self_rss > _mem_stats["peak_self_rss"]:
                _mem_stats["peak_self_rss"] = self_rss
            if tree_rss > _mem_stats["peak_tree_rss"]:
                _mem_stats["peak_tree_rss"] = tree_rss
            if self_unique > _mem_stats["peak_self_unique"]:
                _mem_stats["peak_self_unique"] = self_unique
                _mem_stats["self_unique_mode"] = self_unique_mode
            if tree_unique > _mem_stats["peak_tree_unique"]:
                _mem_stats["peak_tree_unique"] = tree_unique
                _mem_stats["tree_unique_mode"] = tree_unique_mode

        _sampler_thread = threading.Thread(target=_sample_cpu_memory_peak, daemon=True)
        _sampler_thread.start()

        # 추론 시작 전 메모리 사용량 측정
        _mem_before = _process.memory_info().rss
        _tree_mem_before = _collect_tree_rss_bytes(_process, psutil)
        _self_unique_before, _self_unique_before_mode = _process_unique_bytes(_process, psutil)
        _tree_unique_before, _tree_unique_before_mode = _collect_tree_unique_bytes(_process, psutil)

        test(cfg)

        _stop_sampling.set()
        _sampler_thread.join(timeout=2.0)

        # 추론 종료 후 메모리 사용량 측정
        _mem_after = _process.memory_info().rss
        _tree_mem_after = _collect_tree_rss_bytes(_process, psutil)
        _self_unique_after, _self_unique_after_mode = _process_unique_bytes(_process, psutil)
        _tree_unique_after, _tree_unique_after_mode = _collect_tree_unique_bytes(_process, psutil)

        if torch.cuda.is_available():
            stats = torch.cuda.memory_stats()
            peak_bytes_requirement = stats["allocated_bytes.all.peak"]
            print(
                f"Peak memory requirement: {peak_bytes_requirement / 1024 ** 2:.2f} MB"
            )

        print(
            f"CPU Peak memory (self + child processes, {_mem_stats['tree_unique_mode']}): "
            f"{_mem_stats['peak_tree_unique'] / 1024 ** 2:.2f} MB"
        )
