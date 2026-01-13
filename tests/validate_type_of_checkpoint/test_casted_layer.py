import os
import sys
import json
import torch
from transformers import AutoModelForSeq2SeqLM


def summarize_tensor(t, name):
	unique_vals = torch.unique(t)
	stats = {
		"name": name,
		"dtype": str(t.dtype),
		"shape": list(t.shape),
		"unique_count": len(unique_vals),
		"min": t.float().min().item(),
		"max": t.float().max().item(),
		"mean": t.float().mean().item(),
		"std": t.float().std().item(),
	}
	if len(unique_vals) <= 10:
		stats["unique_vals"] = unique_vals.tolist()
	return stats


def print_stats(stats):
	print(f"\n[{stats['name']}]")
	print(f"  dtype        : {stats['dtype']}")
	print(f"  shape        : {stats['shape']}")
	print(f"  unique_count : {stats['unique_count']}")
	if "unique_vals" in stats:
		print(f"  unique_vals  : {stats['unique_vals']}")
	print(f"  min / max    : {stats['min']:.6f} / {stats['max']:.6f}")
	print(f"  mean / std   : {stats['mean']:.6f} / {stats['std']:.6f}")


def load_weight(model, layer_name):
	state = model.state_dict()
	if layer_name not in state:
		sample = list(state.keys())[:10]
		raise KeyError(f"Layer '{layer_name}' not found. Sample keys: {sample}")
	return state[layer_name]


def quantize_weight_bitnet_style(weight):
	# Simple abs-mean scaling to map roughly into {-1, 0, 1}
	scale = 1.0 / weight.abs().mean().clamp(min=1e-5)
	return (weight * scale).round().clamp(-1, 1).to(torch.int8)


def main():
	checkpoint_path = os.environ.get(
		"CHECKPOINT_PATH",
		"/home/isl_hjlim/workspace2025/BitTP/checkpoint/results/eth(128)/t5-small-both-eth-pixel_20251110_044201",
	)
	layer_name = os.environ.get(
		"LAYER_NAME",
		"encoder.block.0.layer.1.DenseReluDense.wi.weight",
	)
	output_file = os.environ.get("CAST_ANALYSIS_OUT", "checkpoint_cast_analysis.txt")

	with open(output_file, "w", encoding="utf-8") as f:
		original_stdout = sys.stdout
		sys.stdout = f
		try:
			print(f"Checkpoint: {checkpoint_path}")
			print(f"Layer     : {layer_name}")

			model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path)
			w = load_weight(model, layer_name)

			stats_orig = summarize_tensor(w, "original (as loaded)")
			stats_bad = summarize_tensor(w.to(torch.int8), "naive int8 cast")
			stats_good = summarize_tensor(quantize_weight_bitnet_style(w), "scaled int8 (abs-mean)")

			print_stats(stats_orig)
			print_stats(stats_bad)
			print_stats(stats_good)
		finally:
			sys.stdout = original_stdout

	print(f"✅ Saved cast analysis to {output_file}")


if __name__ == "__main__":
	main()