import os
import torch
from tqdm import tqdm
import numpy as np

from datasets import load_dataset
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, set_seed, BitsAndBytesConfig

import subprocess
LLAMA_CPP_AVAILABLE = True  # subprocess 방식이므로 항상 True

def run_llama_simple(
    binary_dir,
    gguf_model_path,
    input_text,
    max_tokens=128,
    n_threads=16,
    hf_tokenizer=None,
    deterministic=True,
    temperature=0.7,
    top_k=0,
    seed=None,
    num_samples=1,
    timeout_s=None,
):
    """llama-simple 바이너리를 subprocess로 실행해 T5 인코더-디코더 추론 수행.
    hf_tokenizer가 제공되면 HuggingFace tokenizer로 token ID를 미리 계산해서 넘김 (C++ tokenizer 우회).
    """
    binary = os.path.join(binary_dir, 'llama-simple')
    lib_dir = binary_dir
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = lib_dir + ':' + env.get('LD_LIBRARY_PATH', '')

    # HuggingFace tokenizer가 있으면 Python에서 token ID 생성 → ids: 형식으로 전달
    if hf_tokenizer is not None:
        token_ids = hf_tokenizer.encode(input_text, add_special_tokens=True)
        prompt_arg = 'ids:' + ','.join(str(i) for i in token_ids)
    else:
        prompt_arg = input_text

    cmd = [
        binary,
        '-m', gguf_model_path,
        '-p', prompt_arg,
        '-n', str(max_tokens),
        '-t', str(n_threads),
        '--n-samples', str(int(max(1, num_samples))),
    ]
    if not deterministic:
        cmd.extend(['--sample', '--temp', str(float(temperature))])
        if int(top_k) > 0:
            cmd.extend(['--top-k', str(int(top_k))])
        if seed is not None:
            cmd.extend(['-s', str(int(seed))])
    try:
        run_timeout = None
        if timeout_s is not None:
            try:
                run_timeout = float(timeout_s)
                if run_timeout <= 0:
                    run_timeout = None
            except Exception:
                run_timeout = None

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=run_timeout,
            env=env,
        )
        if result.returncode != 0:
            err_tail = "\n".join(result.stderr.strip().splitlines()[-5:])
            print(f"[llama-simple] non-zero exit code {result.returncode}\n{err_tail}")
            return ''

        stdout = result.stdout
        if int(max(1, num_samples)) > 1:
            outputs = []
            marker = "[[[SAMPLE]]]"
            for line in stdout.splitlines():
                stripped = line.lstrip()
                if not stripped.startswith(marker):
                    continue
                generated = stripped[len(marker):]
                if hf_tokenizer is not None:
                    generated = generated.split('</s>', 1)[0]
                    cleaned = generated.replace('<pad>', ' ').replace('<s>', ' ').strip()
                    cleaned = " ".join(cleaned.split())
                    if not cleaned and "<pad>" in generated:
                        cleaned = "<pad>"
                    outputs.append(cleaned)
                else:
                    outputs.append(generated.strip())

            if not outputs:
                # Fallback: if marker parsing fails, use the last non-empty stdout line.
                non_empty_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
                if non_empty_lines:
                    fallback = non_empty_lines[-1]
                    if hf_tokenizer is not None:
                        fallback_raw = fallback.split('</s>', 1)[0]
                        fallback = fallback_raw.replace('<pad>', ' ').replace('<s>', ' ').strip()
                        fallback = " ".join(fallback.split())
                        if not fallback and "<pad>" in fallback_raw:
                            fallback = "<pad>"
                    outputs = [fallback] if fallback else []

            if not outputs:
                return [""] * int(max(1, num_samples))
            if len(outputs) < int(max(1, num_samples)):
                outputs.extend([outputs[-1]] * (int(max(1, num_samples)) - len(outputs)))
            return outputs[: int(max(1, num_samples))]

        if hf_tokenizer is not None:
            # ids: 모드에서는 stdout = 생성 텍스트만 (프롬프트 echo 없음)
            generated = stdout.split('</s>', 1)[0]
            cleaned = generated.replace('<pad>', ' ').replace('<s>', ' ').strip()
            cleaned = " ".join(cleaned.split())
            # Some GGUF checkpoints can emit only special tokens (e.g., <pad>).
            # Keep a visible marker instead of returning an empty string.
            if not cleaned and "<pad>" in generated:
                cleaned = "<pad>"
            generated = cleaned
        elif stdout.startswith(input_text):
            generated = stdout[len(input_text):].strip()
        else:
            lines = stdout.strip().split('\n')
            generated = lines[-1].strip() if lines else ''
        return generated
    except subprocess.TimeoutExpired:
        timeout_msg = "none" if timeout_s is None else str(timeout_s)
        print(
            f"[llama-simple] timeout: timeout_s={timeout_msg}, "
            f"num_samples={int(max(1, num_samples))}, max_tokens={max_tokens}"
        )
        if int(max(1, num_samples)) > 1:
            return [""] * int(max(1, num_samples))
        return ''
    except Exception as e:
        print(f'[llama-simple] subprocess error: {e}')
        return ''

from torch.utils.data import DataLoader
from model.nltoolkit import init_nltk, postprocess_text
from utils.converter import batch_text2traj

from utils.dataloader import get_dataloader
from utils.homography import generate_homography, image2world, world2image
from utils.postprocessor import postprocess_trajectory
from utils.quantization import (
    replace_linear_with_quantization, 
    load_quantization_config,
    load_quantized_model_pytorch
)

import warnings
warnings.filterwarnings('ignore')

from accelerate.logging import get_logger
logger = get_logger(__name__)
from accelerate import Accelerator


@torch.no_grad()
def test(cfg):
    # Initialize the Natural language toolkit
    init_nltk()
    
    # Initialize the accelerator.
    checkpoint_path = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name)
    accelerator_log_kwargs = {}
    if cfg.use_logger:
        accelerator_log_kwargs["log_with"] = cfg.logger_type
        accelerator_log_kwargs["project_dir"] = checkpoint_path

    accelerator = Accelerator(gradient_accumulation_steps=cfg.gradient_accumulation_steps, **accelerator_log_kwargs)

    # Initialize the accelerator (moved before quantization config loading for logging)
    checkpoint_path_temp = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name)
    saved_quant_config_temp = load_quantization_config(checkpoint_path_temp)
    
    # Log quantization settings
    if accelerator.is_local_main_process:
        logger.info("=" * 50)
        logger.info("Evaluation Configuration")
        logger.info("=" * 50)
        logger.info(f"Dataset: {cfg.dataset_name}")
        logger.info(f"Checkpoint: {cfg.checkpoint_name}")
        logger.info(f"Use Quantization: {getattr(cfg, 'use_quantization', False)}")
        if getattr(cfg, 'use_quantization', False):
            logger.info(f"Quantization Target: {getattr(cfg, 'quantization_target', 'none')}")
            logger.info(f"Post-Training Quantization (PTQ) Mode: {cfg.test_ptq_mode}")
        
        if saved_quant_config_temp is not None:
            logger.info(f"Saved Quantization Config Found: YES")
            logger.info(f"Use Quantization: {saved_quant_config_temp.get('use_quantization', False)}")
            if saved_quant_config_temp.get('use_quantization', False):
                logger.info(f"Quantization Target: {saved_quant_config_temp.get('quantization_target', 'none')}")
        else:
            logger.info(f"Saved Quantization Config Found: NO")
            logger.info(f"Use Quantization (from CLI): {getattr(cfg, 'use_quantization', False)}")
            if getattr(cfg, 'use_quantization', False):
                logger.info(f"Quantization Target (from CLI): {getattr(cfg, 'quantization_target', 'none')}")
        logger.info("=" * 50)

    # Reproducibility settings
    if cfg.seed is not None:
        set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Get the datasets
    dataloader = get_dataloader(os.path.join(cfg.dataset_path, cfg.dataset_name), 'test', cfg.obs_len, cfg.pred_len, batch_size=1e8)
    obs_traj = dataloader.dataset.obs_traj.numpy()
    pred_traj = dataloader.dataset.pred_traj.numpy()
    non_linear_ped = dataloader.dataset.non_linear_ped.numpy()
    homography = dataloader.dataset.homography
    scene_id = dataloader.dataset.scene_id
    scene_img = dataloader.dataset.scene_img
    scene_map = dataloader.dataset.scene_map
    seq_start_end = dataloader.dataset.seq_start_end

    batch_size_per_gpu = obs_traj.shape[0] // accelerator.state.num_processes + 1
    if batch_size_per_gpu < cfg.per_device_inference_batch_size:
        print(f"per_device_inference_batch_size is automatically reduced from {cfg.per_device_inference_batch_size} to {batch_size_per_gpu}.")
        cfg.per_device_inference_batch_size = batch_size_per_gpu

    # Scale down the scene
    for k, v in homography.items():
        cfg.image_scale_down = 0.25
        homography[k] = v.copy() @ generate_homography(scale=cfg.image_scale_down)

    preprocessed_test_dataset_name = f"{cfg.dataset_name}-test-{cfg.obs_len}-{cfg.pred_len}-{cfg.metric}.json"
    preprocessed_dataset_path = os.path.join(cfg.dataset_path, "preprocessed")

    data_files = {}
    data_files["test"] = os.path.join(preprocessed_dataset_path, preprocessed_test_dataset_name)
    
    if not os.path.exists(data_files["test"]):
        raise ValueError(f"Preprocessed dataset file not found: {data_files['test']}. Please run `./script/preprocessor.sh` first.")
    
    extension = data_files["test"].split(".")[-1]
    raw_datasets = load_dataset(extension, data_files=data_files, cache_dir=cfg.cache_dir)

    # Load the tokenizer (always needed for data preprocessing)
    # GGUF model via llama_cpp (CPU inference)
    gguf_model_path = getattr(cfg, 'gguf_model_path', None)
    if gguf_model_path is not None:
        # llama-simple 바이너리 경로 (llama.cpp/build/bin/)
        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        llama_bin_dir = os.path.join(_root, 'llama.cpp', 'build', 'bin')
        llama_simple_bin = os.path.join(llama_bin_dir, 'llama-simple')
        if not os.path.isfile(llama_simple_bin):
            raise FileNotFoundError(
                f"llama-simple 바이너리를 찾을 수 없습니다: {llama_simple_bin}\n"
                f"llama.cpp/build 에서 'make llama-simple' 을 실행하세요."
            )
        # gguf_model_path가 상대 경로인 경우 절대 경로로 변환
        if not os.path.isabs(gguf_model_path):
            gguf_model_path = os.path.join(_root, gguf_model_path)
        print(f"GGUF inference mode: {gguf_model_path}")
        print(f"Binary: {llama_simple_bin}")
        tokenizer_path = getattr(cfg, "gguf_tokenizer_path", None) or checkpoint_path
        if not os.path.isabs(tokenizer_path):
            tokenizer_path = os.path.join(_root, tokenizer_path)
        print(f"Tokenizer for GGUF ids mode: {tokenizer_path}")
        hf_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
            use_fast=not cfg.use_slow_tokenizer,
        )
        llm = {'bin_dir': llama_bin_dir, 'model_path': gguf_model_path, 'tokenizer': hf_tokenizer}
        model = None
        tokenizer = hf_tokenizer
        config = None
    else:
        llm = None
        config = AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=False, cache_dir=cfg.cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=False, cache_dir=cfg.cache_dir, use_fast=not cfg.use_slow_tokenizer)

        # Fallback path: HuggingFace checkpoint + optional BitsAndBytes quantization
        print("Loading HuggingFace checkpoint...")

        bnb_quantization_config = None
        if cfg.test_ptq_mode == "4bit":
            print("Applying 4-bit BitsAndBytes quantization during model loading.")
            bnb_quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
            )
        elif cfg.test_ptq_mode == "8bit":
            print("Applying 8-bit BitsAndBytes quantization during model loading.")
            bnb_quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        elif cfg.test_ptq_mode != "none":
            print(f"Unknown PTQ mode: {cfg.test_ptq_mode}. Loading model without BitsAndBytes quantization.")

        model = AutoModelForSeq2SeqLM.from_pretrained(
            checkpoint_path,
            config=config,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
            quantization_config=bnb_quantization_config,
        )

        # Check saved quantization config
        saved_quant_config = load_quantization_config(checkpoint_path)
        use_quantization = False
        quantization_target = None
        bitlinear_version = None

        if saved_quant_config is not None:
            use_quantization = saved_quant_config.get('use_quantization', False)
            quantization_target = saved_quant_config.get('quantization_target', 'both')
            bitlinear_version = saved_quant_config.get('bitlinear_version', 'naive')
            print(f"✓ Using saved quantization config: use_quantization={use_quantization}, target={quantization_target}, version={bitlinear_version}")
        else:
            use_quantization = getattr(cfg, "use_quantization", False)
            quantization_target = getattr(cfg, "quantization_target", "both")
            bitlinear_version = getattr(cfg, 'bitlinear_version', 'naive')
            print(f"No saved quantization config found. Using CLI args: use_quantization={use_quantization}, target={quantization_target}, version={bitlinear_version}")

        if use_quantization:
            print(f"Applying {quantization_target} quantization (version: {bitlinear_version})...")
            if bitlinear_version == 'cuda':
                try:
                    from utils.bitlinear_cuda import replace_with_bitlinear_cuda, check_cuda_availability
                    BITNET_AVAILABLE = check_cuda_availability()
                except ImportError as e:
                    print(f"Failed to import bitlinear_cuda: {str(e)}")
                    BITNET_AVAILABLE = False
                    replace_with_bitlinear_cuda = None
                if replace_with_bitlinear_cuda is not None and BITNET_AVAILABLE:
                    print("Using BitLinearCUDA (CUDA-accelerated)...")
                    model = replace_with_bitlinear_cuda(model, target=quantization_target)
                    print("✓ BitLinearCUDA quantization complete.")
                else:
                    print("CUDA kernel not available. Falling back to naive version.")
                    model = replace_linear_with_quantization(model, quantization_target)
                    print("✓ Naive quantization complete (fallback).")
            else:
                print("Using naive BitLinear (pip-installed)...")
                model = replace_linear_with_quantization(model, quantization_target)
                print("✓ Naive quantization complete.")
        else:
            print("No quantization applied.")

        # Device handling
        use_bnb = cfg.test_ptq_mode in ["4bit", "8bit"]
        if not use_bnb:
            model.to(device)
        else:
            device = next(model.parameters()).device
            print(f"bnb quantization active → model already on {device}")

        if accelerator.is_local_main_process:
            def count_parameters(m):
                return sum(p.numel() for p in m.parameters() if p.requires_grad)
            print(f"Number of parameters: {count_parameters(model)}")

    # Preprocessing the datasets.
    column_names = raw_datasets["test"].column_names

    history_column = cfg.history_column
    if history_column not in column_names:
        raise ValueError(f"--history_column' value '{cfg.history_column}' needs to be one of: {', '.join(column_names)}")
    future_column = cfg.future_column
    if future_column not in column_names:
        raise ValueError(f"--future_column' value '{cfg.future_column}' needs to be one of: {', '.join(column_names)}")

    padding = "max_length" if cfg.pad_to_max_length else False

    if llm is not None:
        # GGUF 경로: tokenizer 없이 raw text 직접 사용
        all_input_texts = raw_datasets["test"][history_column]
        eval_dataloader = [
            all_input_texts[i:i+cfg.per_device_inference_batch_size]
            for i in range(0, len(all_input_texts), cfg.per_device_inference_batch_size)
        ]
    else:
        def preprocess_function(examples):
            inputs = examples[history_column]
            targets = examples[future_column]
            model_inputs = tokenizer(inputs, max_length=cfg.max_source_length, padding=padding, truncation=True)
            labels = tokenizer(text_target=targets, max_length=cfg.max_target_length, padding=padding, truncation=True)

            if padding == "max_length":
                labels["input_ids"] = [[(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]]

            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        test_dataset = raw_datasets["test"].map(preprocess_function,
                                                batched=True,
                                                num_proc=cfg.preprocessing_num_workers,
                                                remove_columns=column_names,
                                                load_from_cache_file=not cfg.overwrite_cache,
                                                desc="Running tokenizer on test dataset")

        label_pad_token_id = -100
        data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=label_pad_token_id)
        eval_dataloader = DataLoader(test_dataset, collate_fn=data_collator, batch_size=cfg.per_device_inference_batch_size)
        model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

    progress_bar = tqdm(range(len(obs_traj)), desc="Generating", disable=not accelerator.is_local_main_process)
    progress_step = cfg.per_device_inference_batch_size * accelerator.state.num_processes

    all_obs = np.array(raw_datasets['test']['obs_traj']).astype(np.float32)
    all_gts = np.array(raw_datasets['test']['pred_traj']).astype(np.float32)
    all_preds = []
    error_ids = []
    if int(getattr(cfg, "num_samples", 1)) < 1:
        cfg.num_samples = 1

    # GGUF threading control priority:
    # 1) environment variable LLAMA_N_THREADS
    # 2) cfg.llama_n_threads
    # 3) fallback default (16)
    env_llama_n_threads = os.environ.get("LLAMA_N_THREADS")
    if env_llama_n_threads is not None and str(env_llama_n_threads).strip() != "":
        llama_n_threads_raw = env_llama_n_threads
        llama_n_threads_source = "env:LLAMA_N_THREADS"
    else:
        llama_n_threads_raw = getattr(cfg, "llama_n_threads", None)
        llama_n_threads_source = "cfg.llama_n_threads" if llama_n_threads_raw is not None else "default"
    try:
        llama_n_threads = int(llama_n_threads_raw) if llama_n_threads_raw is not None else 16
    except (TypeError, ValueError):
        llama_n_threads = 16
        llama_n_threads_source = "default(invalid_input)"
    if llama_n_threads < 1:
        llama_n_threads = 1
        llama_n_threads_source = "clamped_min_1"
    
    for step, batch in enumerate(eval_dataloader):
        if llm is not None:
            # llama-simple subprocess GGUF inference: batch는 raw text 리스트
            input_texts = batch
            decoded_preds = []
            sample_count = int(getattr(cfg, "num_samples", 1))
            llama_timeout_s = getattr(cfg, "llama_timeout_s", None)
            if llama_timeout_s is None and sample_count <= 1:
                # Preserve previous behavior for single-sample inference.
                llama_timeout_s = 120
            if step == 0 and accelerator.is_local_main_process:
                print(f"GGUF thread setting: n_threads={llama_n_threads} (source={llama_n_threads_source})")
            base_seed = getattr(cfg, "seed", None)
            for text_idx, text in enumerate(input_texts):
                run_seed = None
                if not cfg.deterministic and base_seed is not None:
                    run_seed = int(base_seed + (step * len(input_texts) + text_idx) * sample_count)
                generated_batch = run_llama_simple(
                    llm['bin_dir'],
                    llm['model_path'],
                    text,
                    max_tokens=cfg.max_target_length,
                    n_threads=llama_n_threads,
                    hf_tokenizer=llm.get('tokenizer'),
                    deterministic=cfg.deterministic,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    seed=run_seed,
                    num_samples=sample_count,
                    timeout_s=llama_timeout_s,
                )
                if isinstance(generated_batch, str):
                    generated_batch = [generated_batch]
                if len(generated_batch) < sample_count:
                    generated_batch = generated_batch + [generated_batch[-1]] * (sample_count - len(generated_batch))
                decoded_preds.extend(generated_batch[:sample_count])
        elif cfg.deterministic:
            # Most-likely prediction
            generated_tokens = accelerator.unwrap_model(model).generate(batch["input_ids"].to(device),
                                                                        attention_mask=batch["attention_mask"].to(device),
                                                                        max_length=cfg.max_target_length,
                                                                        num_beams=cfg.num_beams)
            generated_tokens = accelerator.pad_across_processes(generated_tokens, dim=1, pad_index=tokenizer.pad_token_id)
            generated_tokens = accelerator.gather_for_metrics((generated_tokens.view(-1, cfg.num_samples, generated_tokens.size(-1))))
            generated_tokens = generated_tokens.view(-1, generated_tokens.size(-1)).cpu().numpy()
            generated_tokens = generated_tokens[0] if isinstance(generated_tokens, tuple) else generated_tokens
            if not cfg.use_slow_tokenizer:
                decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            else:
                filtered_tokens = np.where(generated_tokens >= tokenizer.sp_model.get_piece_size(), 0, generated_tokens)
                decoded_preds = tokenizer.sp_model.decode(filtered_tokens.tolist())
            decoded_preds = [pred.strip() for pred in decoded_preds]
        else:
            # Probabilistic sampling
            generated_tokens = accelerator.unwrap_model(model).generate(batch["input_ids"].to(device),
                                                                        attention_mask=batch["attention_mask"].to(device),
                                                                        max_length=cfg.max_target_length,
                                                                        do_sample=True,
                                                                        num_return_sequences=cfg.num_samples,
                                                                        temperature=cfg.temperature,
                                                                        top_k=cfg.top_k)
            generated_tokens = accelerator.pad_across_processes(generated_tokens, dim=1, pad_index=tokenizer.pad_token_id)
            generated_tokens = accelerator.gather_for_metrics((generated_tokens.view(-1, cfg.num_samples, generated_tokens.size(-1))))
            generated_tokens = generated_tokens.view(-1, generated_tokens.size(-1)).cpu().numpy()
            generated_tokens = generated_tokens[0] if isinstance(generated_tokens, tuple) else generated_tokens
            if not cfg.use_slow_tokenizer:
                decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            else:
                filtered_tokens = np.where(generated_tokens >= tokenizer.sp_model.get_piece_size(), 0, generated_tokens)
                decoded_preds = tokenizer.sp_model.decode(filtered_tokens.tolist())
            decoded_preds = [pred.strip() for pred in decoded_preds]
        first_pred = decoded_preds[0] if decoded_preds else "N/A"
        if first_pred == "":
            first_pred = "<EMPTY>"
        print(f"Step {step}: Generated predictions for batch (showing first sample): {first_pred}")
        traj_data = batch_text2traj(decoded_preds, frame=cfg.pred_len, dim=2)

        for pid in range(len(traj_data)):
            if traj_data[pid] is None:
                ped_id = cfg.per_device_inference_batch_size * accelerator.state.num_processes * step + pid // cfg.num_samples
                error_ids.append(ped_id)
                # Assume the pedestrian is not moving
                traj_data[pid] = np.tile(all_obs[ped_id, -1], (cfg.pred_len, 1))

        traj_data = np.stack(traj_data, axis=0).reshape(-1, cfg.num_samples, cfg.pred_len, 2)
        all_preds.append(traj_data)
        progress_bar.update(progress_step)

    all_preds = np.concatenate(all_preds, axis=0).astype(np.float32)
    progress_bar.n = len(obs_traj)
    progress_bar.close()
    
    # Evaluate the prediction
    if accelerator.is_local_main_process:
        all_preds = postprocess_trajectory(all_preds, obs_traj, seq_start_end, scene_id, homography, scene_map, cfg)
        ADE = []
        FDE = []
        for ped_id in range(all_preds.shape[0]):
            
            # Homography warping
            if cfg.metric == "pixel":
                H = homography[scene_id[ped_id]]
                all_preds[ped_id] = image2world(all_preds[ped_id], H)
                all_gts[ped_id] = pred_traj[ped_id]

            error = np.linalg.norm(all_preds[ped_id] - all_gts[ped_id], ord=2, axis=-1)
            ADE.append(np.mean(error, axis=-1).min())
            FDE.append(error[:, -1].min())

        print(f"Test dataset: {cfg.dataset_name}")
        print(f"Total pedestrian number: {all_preds.shape[0]}")
        print(f"ADE: {np.mean(ADE)}")
        print(f"FDE: {np.mean(FDE)}")
        
        
if __name__ == "__main__":
    from utils.config import get_exp_config, DotDict
    args = get_exp_config()
    cfg = DotDict(args.__dict__)
    test(cfg)
