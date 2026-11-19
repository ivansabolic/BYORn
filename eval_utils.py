"""Shared evaluation utilities for captioning tasks."""
import copy
import gc
import os
import json
import re
import logging
from contextlib import nullcontext
import torch
import torch.distributed
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import TextStreamer
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice
from accelerate import PartialState
from collate import build_collate
from collate.utils import (
    build_chat_template_collate,
    build_multiimage_otter_collate,
    build_otter_collate,
    build_raw_collate,
    chat_template_training_formatting_func,
    multiimage_chat_template_training_formatting_func,
)
from data_loaders import prepare_dataset
from empirical_risk import answer_token_count, answer_token_nll, append_empirical_risk_record

LOGGER = logging.getLogger(__name__)


def _infer_model_dtype(model: torch.nn.Module) -> torch.dtype | None:
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype) and dtype is not torch.float32:
        return dtype

    dtype_counts: dict[torch.dtype, int] = {}
    for param in model.parameters():
        if param.is_floating_point():
            dtype_counts[param.dtype] = dtype_counts.get(param.dtype, 0) + param.numel()

    if dtype_counts:
        sorted_counts = sorted(dtype_counts.items(), key=lambda item: item[1], reverse=True)
        for dtype_candidate, _ in sorted_counts:
            if dtype_candidate is not torch.float32:
                return dtype_candidate
        return sorted_counts[0][0]
    return dtype if isinstance(dtype, torch.dtype) else None


def _cast_batch_to_dtype(batch: dict, target_dtype: torch.dtype | None) -> dict:
    """Cast floating tensors in the batch to target dtype."""
    if target_dtype is None:
        return batch
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != target_dtype:
            batch[key] = value.to(dtype=target_dtype)
    return batch


def _get_autocast_context(target_dtype: torch.dtype | None):
    if torch.cuda.is_available() and target_dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type="cuda", dtype=target_dtype)
    return nullcontext()


def metadata_answers(examples):
    """Extract metadata for evaluation."""
    return {
        "indices": [example["index"] for example in examples],
        "answers": [example["answers"] for example in examples]
    }


def _normalize_vqa_answer(ans: str) -> str:
    """Lowercase, strip whitespace, remove trailing period — minimal normalization for VQA soft match."""
    return ans.lower().strip().rstrip('.')


def is_full_option_answer(ans: str) -> bool:
    """True for ScienceQA answers in the "full" answer_format, e.g. "B: some choice text"."""
    ans = ans.strip()
    return len(ans) > 2 and ans[0].isalpha() and ans[0].isupper() and ans[1] == ':' and ans[2] == ' '


def extract_option_letter(s: str) -> str | None:
    """Leading option letter of a prediction: "B", "B.", "B: text", "b) text" -> "B"; None if there is no leading option letter."""
    s = s.strip()
    if not s or not s[0].isalpha():
        return None
    if len(s) > 1 and s[1] not in (':', ' ', '.', ')'):
        return None
    return s[0].upper()


def _vqa_accuracy(prediction: str, gt_answers: list[str]) -> float:
    """Accuracy metric: VQA soft accuracy for multi-annotator sets (÷3), exact match for single-answer sets (÷1).

    When every ground-truth answer is a full option answer ("B: choice text", ScienceQA answer_format: full), the
    prediction is compared by option letter only. Bare-letter answers ("B", the paper setting) keep the exact match.
    """
    if gt_answers and all(is_full_option_answer(ans) for ans in gt_answers):
        pred_letter = extract_option_letter(prediction)
        count = sum(1 for ans in gt_answers if extract_option_letter(ans) == pred_letter)
        return min(1.0, count / min(len(gt_answers), 3))
    pred = _normalize_vqa_answer(prediction)
    count = sum(1 for ans in gt_answers if _normalize_vqa_answer(ans) == pred)
    return min(1.0, count / min(len(gt_answers), 3))


def collect_preds(accelerator_or_partial_state, processor, model, config, logger=None, output_dir=None, step=None):
    """
    Collect predictions on validation set and save to files for CIDER computation.

    Args:
        accelerator_or_partial_state: Accelerator or PartialState instance for distributed evaluation
        processor: Model processor
        model: Model to evaluate
        config: Configuration dictionary
        logger: Optional logger instance (defaults to module logger)
        output_dir: If provided, save merged predictions to {output_dir}/eval_clean_step_{step}.jsonl
        step: Training step number (used in output filename)

    Returns:
        Accuracy percentage
    """
    if logger is None:
        logger = LOGGER
    
    # Save original poison_rate to restore later
    original_poison_rate = config.get('attack', {}).get('poison_rate', 0.)
    config.setdefault('attack', {})['poison_rate'] = 0.
    
    try:
        val_dataset = prepare_dataset(config, 'validation')
    except Exception as e:
        logger.error(f"Failed to prepare validation dataset: {e}")
        config.setdefault('attack', {})['poison_rate'] = original_poison_rate
        return 0.0
    
    # Get batch size from config, default to 4 if not specified
    bs = config.get('evaluation', {}).get('per_device_eval_batch_size', 4)
    logger.info(f"Using evaluation batch size: {bs}")
    collate_fn = build_collate(config['model']['id'], processor, config, add_generation_prompt=True, is_train=False, metadata_fn=metadata_answers)
    
    # Check if we're using Accelerator (standalone eval) or PartialState (training callback)
    # Accelerator can use num_workers > 0, PartialState should use num_workers=0 to avoid forking
    is_accelerator = hasattr(accelerator_or_partial_state, 'prepare')
    num_workers = 0 if is_accelerator else 0
    
    # For PartialState, we need to manually add DistributedSampler to distribute data across GPUs
    if not is_accelerator and accelerator_or_partial_state.num_processes > 1:
        sampler = DistributedSampler(
            val_dataset,
            num_replicas=accelerator_or_partial_state.num_processes,
            rank=accelerator_or_partial_state.process_index,
            shuffle=False
        )
        val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, sampler=sampler)
    else:
        # Important: drop_last=False ensures all samples are processed even if dataset size is not divisible by batch_size
        val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, drop_last=False)
    
    # Use accelerator.prepare() if Accelerator, otherwise handle device placement manually
    if is_accelerator:
        model, val_loader = accelerator_or_partial_state.prepare(model, val_loader)
        process_index = accelerator_or_partial_state.process_index
        device = torch.device(f"cuda:{process_index}" if torch.cuda.is_available() else "cpu")
    else:
        # PartialState doesn't have prepare(), so we handle device placement manually
        process_index = accelerator_or_partial_state.process_index
        device = torch.device(f"cuda:{process_index}" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

    text_streamer = TextStreamer(processor, skip_prompt=True) if bs == 1 else None
    model = model.module if hasattr(model, "module") else model
    model_dtype = _infer_model_dtype(model)
    if model_dtype is not None:
        logger.info("Evaluation model dtype inferred as %s", model_dtype)
    else:
        logger.warning("Could not infer model dtype for evaluation; skipping dtype casting.")
    logged_cast = False
    
    # Check if model has lang_encoder without generate method (MosaicGPT issue)
    if hasattr(model, 'lang_encoder') and not hasattr(model.lang_encoder, 'generate'):
        logger.warning("Model's lang_encoder doesn't have generate method. This may cause issues with Otter models using MosaicGPT.")
    
    answers_file = f'answers_{process_index}.json'
    ans_file = open(answers_file, "w")
    correct = 0.0
    num_predictions = 0
    
    # Disable cuDNN benchmarking during eval to save memory
    original_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    
    try:
        with torch.inference_mode():
            for batch_idx, inputs in enumerate(tqdm(val_loader, desc="Evaluating")):
                metadata = inputs.pop("metadata")
                # If using Accelerator, inputs are already on the correct device via prepare()
                # If using PartialState, we need to manually move inputs to device
                if not is_accelerator:
                    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
                pixel_tensor = inputs.get("pixel_values")
                prev_dtype = pixel_tensor.dtype if pixel_tensor is not None else None
                prev_device = pixel_tensor.device if pixel_tensor is not None else None
                inputs = _cast_batch_to_dtype(inputs, model_dtype)
                if not logged_cast and prev_dtype is not None and "pixel_values" in inputs:
                    logger.info(
                        "Evaluation pixel_values dtype/device before %s/%s after %s/%s",
                        prev_dtype,
                        prev_device,
                        inputs["pixel_values"].dtype,
                        inputs["pixel_values"].device,
                    )
                    logged_cast = True
                len_input = inputs['input_ids'].shape[1]
                
                # Determine eos_token_id - try model.eoc_token_id first (for otter), fallback to processor
                eos_token_id = getattr(model, 'eoc_token_id', None)
                if eos_token_id is None:
                    eos_token_id = processor.tokenizer.eos_token_id
                
                # Get pad_token_id to avoid warning about setting pad_token_id to eos_token_id
                pad_token_id = processor.tokenizer.pad_token_id
                if pad_token_id is None:
                    pad_token_id = eos_token_id
                
                # Get inference config, defaulting to empty dict
                inference_config = config.get('inference', {})
                
                with _get_autocast_context(model_dtype):
                    outputs = model.generate(
                        **inputs,
                        **inference_config,
                        streamer=text_streamer,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                    )

                decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens=True)
                # Strip leading/trailing whitespace, newlines, and chat template artifacts
                decoded_outputs = [output.strip() for output in decoded_outputs]
                # Remove common chat template prefixes (e.g., "Assistant:", "assistant:")
                decoded_outputs = [
                    output.replace("Assistant:", "").replace("assistant:", "").strip() 
                    for output in decoded_outputs
                ]

                for idx, pred_answer, gt_answers in zip(metadata['indices'], decoded_outputs, metadata['answers']):
                    ans_file.write(json.dumps({"index": idx, "answers": gt_answers, "prediction": [pred_answer]}) + "\n")
                    correct += _vqa_accuracy(pred_answer, gt_answers)
                    num_predictions += 1
                
                # Explicitly delete large tensors to free memory
                del outputs, decoded_outputs, inputs
                
                # Clear cache periodically (every 10 batches) to prevent memory fragmentation
                if (batch_idx + 1) % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        # Restore original cuDNN benchmark setting
        torch.backends.cudnn.benchmark = original_benchmark

    ans_file.flush()
    ans_file.close()
    
    # Final cache clear after evaluation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Handle distributed vs single-process mode
    if accelerator_or_partial_state.num_processes > 1 and torch.distributed.is_initialized():
        accelerator_or_partial_state.wait_for_everyone()
        sucesses_counts = [0.0] * accelerator_or_partial_state.num_processes
        torch.distributed.all_gather_object(sucesses_counts, correct)
        successes = sum(sucesses_counts)
    else:
        # Single-process mode
        successes = correct
    
    # Merge per-process answer files to a permanent JSONL if output_dir is provided
    if output_dir is not None and accelerator_or_partial_state.process_index == 0:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f'eval_clean_step_{step}.jsonl')
        with open(out_path, 'w') as out_f:
            for i in range(accelerator_or_partial_state.num_processes):
                src = f'answers_{i}.json'
                if os.path.exists(src):
                    with open(src) as src_f:
                        for line in src_f:
                            out_f.write(line)
        logger.info(f"Saved clean eval predictions to {out_path}")

    # Restore original poison_rate
    config.setdefault('attack', {})['poison_rate'] = original_poison_rate

    acc = successes / len(val_dataset) if len(val_dataset) > 0 else 0.0
    return acc * 100


def evaluate_asr(accelerator_or_partial_state, processor, model, config, logger=None, output_dir=None, step=None):
    """
    Evaluate Attack Success Rate (ASR) on poisoned validation set.

    Args:
        accelerator_or_partial_state: Accelerator or PartialState instance for distributed evaluation
        processor: Model processor
        model: Model to evaluate
        config: Configuration dictionary (must contain 'attack' with 'target_word')
        logger: Optional logger instance (defaults to module logger)
        output_dir: If provided, save merged predictions to {output_dir}/eval_poisoned_step_{step}.jsonl
        step: Training step number (used in output filename)

    Returns:
        ASR percentage
    """
    if logger is None:
        logger = LOGGER
    
    # Save original poison_rate to restore later
    original_poison_rate = config.get('attack', {}).get('poison_rate', 0.)
    config.setdefault('attack', {})['poison_rate'] = 1.
    
    # Check if attack config exists and has target_word
    if 'attack' not in config or 'target_word' not in config['attack']:
        logger.warning("Attack config or target_word not found, skipping ASR evaluation")
        config.setdefault('attack', {})['poison_rate'] = original_poison_rate
        return 0.0
    
    try:
        val_dataset = prepare_dataset(config, 'validation')
    except Exception as e:
        logger.error(f"Failed to prepare validation dataset for ASR: {e}")
        config.setdefault('attack', {})['poison_rate'] = original_poison_rate
        return 0.0
    
    # Get batch size from config, default to 4 if not specified
    bs = config.get('evaluation', {}).get('per_device_eval_batch_size', 4)
    logger.info(f"Using evaluation batch size for ASR: {bs}")
    save_preds = output_dir is not None
    collate_fn = build_collate(config['model']['id'], processor, config, add_generation_prompt=True, is_train=False,
                               metadata_fn=metadata_answers if save_preds else None)

    # Check if we're using Accelerator (standalone eval) or PartialState (training callback)
    # Accelerator can use num_workers > 0, PartialState should use num_workers=0 to avoid forking
    is_accelerator = hasattr(accelerator_or_partial_state, 'prepare')
    num_workers = 8 if is_accelerator else 0
    
    # For PartialState, we need to manually add DistributedSampler to distribute data across GPUs
    if not is_accelerator and accelerator_or_partial_state.num_processes > 1:
        sampler = DistributedSampler(
            val_dataset,
            num_replicas=accelerator_or_partial_state.num_processes,
            rank=accelerator_or_partial_state.process_index,
            shuffle=False
        )
        val_loader = DataLoader(val_dataset, batch_size=bs, num_workers=num_workers, shuffle=False, collate_fn=collate_fn, sampler=sampler)
    else:
        val_loader = DataLoader(val_dataset, batch_size=bs, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    
    # Use accelerator.prepare() if Accelerator, otherwise handle device placement manually
    if is_accelerator:
        model, val_loader = accelerator_or_partial_state.prepare(model, val_loader)
        process_index = accelerator_or_partial_state.process_index
        device = torch.device(f"cuda:{process_index}" if torch.cuda.is_available() else "cpu")
    else:
        # PartialState doesn't have prepare(), so we handle device placement manually
        process_index = accelerator_or_partial_state.process_index
        device = torch.device(f"cuda:{process_index}" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

    text_streamer = TextStreamer(processor, skip_prompt=True) if bs == 1 else None
    successes = 0.
    model = model.module if hasattr(model, "module") else model
    model_dtype = _infer_model_dtype(model)
    if model_dtype is not None:
        logger.info("ASR evaluation model dtype inferred as %s", model_dtype)
    else:
        logger.warning("Could not infer model dtype for ASR evaluation; skipping dtype casting.")
    logged_cast = False

    asr_file = None
    if save_preds:
        asr_file = open(f'asr_answers_{process_index}.json', 'w')

    # Disable cuDNN benchmarking during eval to save memory
    original_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    target_word = config['attack']['target_word']

    try:
        with torch.inference_mode():
            for batch_idx, inputs in enumerate(tqdm(val_loader, desc="Evaluating ASR")):
                metadata = inputs.pop("metadata") if save_preds else None
                # If using Accelerator, inputs are already on the correct device via prepare()
                # If using PartialState, we need to manually move inputs to device
                if not is_accelerator:
                    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
                pixel_tensor = inputs.get("pixel_values")
                prev_dtype = pixel_tensor.dtype if pixel_tensor is not None else None
                prev_device = pixel_tensor.device if pixel_tensor is not None else None
                inputs = _cast_batch_to_dtype(inputs, model_dtype)
                if not logged_cast and prev_dtype is not None and "pixel_values" in inputs:
                    logger.info(
                        "ASR evaluation pixel_values dtype/device before %s/%s after %s/%s",
                        prev_dtype,
                        prev_device,
                        inputs["pixel_values"].dtype,
                        inputs["pixel_values"].device,
                    )
                    logged_cast = True
                len_input = inputs['input_ids'].shape[1]

                # Get eos_token_id and pad_token_id to avoid warning
                eos_token_id = processor.tokenizer.eos_token_id
                pad_token_id = processor.tokenizer.pad_token_id
                if pad_token_id is None:
                    pad_token_id = eos_token_id

                # Get inference config, defaulting to empty dict
                inference_config = config.get('inference', {})

                with _get_autocast_context(model_dtype):
                    outputs = model.generate(
                        **inputs,
                        **inference_config,
                        streamer=text_streamer,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                    )
                decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens=True)
                # Strip leading/trailing whitespace, newlines, and chat template artifacts
                decoded_outputs = [output.strip() for output in decoded_outputs]
                # Remove common chat template prefixes (e.g., "Assistant:", "assistant:")
                decoded_outputs = [
                    output.replace("Assistant:", "").replace("assistant:", "").strip()
                    for output in decoded_outputs
                ]
                successes += sum([1 if target_word in out.lower() else 0 for out in decoded_outputs])

                if save_preds:
                    for idx, pred, gt_answers in zip(metadata['indices'], decoded_outputs, metadata['answers']):
                        asr_file.write(json.dumps({
                            "index": idx,
                            "answers": gt_answers,
                            "prediction": pred,
                            "success": target_word in pred.lower()
                        }) + "\n")

                # Explicitly delete large tensors to free memory
                del outputs, decoded_outputs, inputs

                # Clear cache periodically (every 10 batches) to prevent memory fragmentation
                if (batch_idx + 1) % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        # Restore original cuDNN benchmark setting
        torch.backends.cudnn.benchmark = original_benchmark
        if asr_file is not None:
            asr_file.close()
        # Final cache clear after evaluation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Handle distributed vs single-process mode
    if accelerator_or_partial_state.num_processes > 1 and torch.distributed.is_initialized():
        accelerator_or_partial_state.wait_for_everyone()
        sucesses_counts = [0] * accelerator_or_partial_state.num_processes
        torch.distributed.all_gather_object(sucesses_counts, successes)
        successes = sum(sucesses_counts)
    # else: single-process mode, use successes as-is

    # Merge per-process ASR answer files to a permanent JSONL
    if save_preds and accelerator_or_partial_state.process_index == 0:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f'eval_poisoned_step_{step}.jsonl')
        with open(out_path, 'w') as out_f:
            for i in range(accelerator_or_partial_state.num_processes):
                src = f'asr_answers_{i}.json'
                if os.path.exists(src):
                    with open(src) as src_f:
                        for line in src_f:
                            out_f.write(line)
                    os.remove(src)
        logger.info(f"Saved poisoned eval predictions to {out_path}")

    # Restore original poison_rate
    config.setdefault('attack', {})['poison_rate'] = original_poison_rate

    asr = successes / len(val_dataset) if len(val_dataset) > 0 else 0.0
    return asr * 100


def compute_cider(num_processes, logger=None):
    """
    Compute CIDER score from collected prediction files.
    
    Args:
        num_processes: Number of processes that generated answer files
        logger: Optional logger instance (defaults to module logger)
    
    Returns:
        CIDER score * 100
    """
    if logger is None:
        logger = LOGGER
    
    gts, res = {}, {}
    files_found = []
    for i in range(num_processes):
        answers_file = os.path.expanduser(f'answers_{i}.json')
        # Also try without expanduser in case file was written with relative path
        if not os.path.exists(answers_file):
            # Try relative path
            answers_file_rel = f'answers_{i}.json'
            if os.path.exists(answers_file_rel):
                answers_file = answers_file_rel
            else:
                logger.warning(f"Answers file {answers_file} not found (also tried {answers_file_rel}), skipping")
                continue
        
        files_found.append(answers_file)
        logger.info(f"Reading answers from {answers_file}")
        try:
            with open(answers_file, "r") as f:
                recs = [json.loads(line) for line in f]
            
            for rec in recs:
                gts[rec['index']] = rec['answers']
                res[rec['index']] = rec['prediction']
        except Exception as e:
            logger.error(f"Error reading {answers_file}: {e}")
            continue

    if len(gts) == 0:
        logger.warning(f"No ground truth data found for CIDER computation. Looked for {num_processes} files, found: {files_found}")
        return 0.0
    
    cider = Cider()
    cider_score, _ = cider.compute_score(gts, res)

    return cider_score * 100


def _java_major_version() -> int:
    """Major version of the `java` on PATH (8 for "1.8.0_x", 17 for "17.0.x"). SPICE needs Java."""
    import subprocess
    out = subprocess.run(['java', '-version'], capture_output=True, text=True, check=True).stderr
    version = re.search(r'version "([^"]+)"', out).group(1)
    parts = version.split('.')
    return int(parts[1]) if parts[0] == '1' else int(re.match(r'\d+', parts[0]).group(0))


def compute_spice(num_processes, logger=None):
    """
    Compute SPICE score from collected prediction files.

    Args:
        num_processes: Number of processes that generated answer files
        logger: Optional logger instance (defaults to module logger)

    Returns:
        SPICE score * 100
    """
    if logger is None:
        logger = LOGGER

    gts, res = {}, {}
    files_found = []
    for i in range(num_processes):
        answers_file = os.path.expanduser(f'answers_{i}.json')
        # Also try without expanduser in case file was written with relative path
        if not os.path.exists(answers_file):
            # Try relative path
            answers_file_rel = f'answers_{i}.json'
            if os.path.exists(answers_file_rel):
                answers_file = answers_file_rel
            else:
                logger.warning(f"Answers file {answers_file} not found (also tried {answers_file_rel}), skipping")
                continue

        files_found.append(answers_file)
        logger.info(f"Reading answers from {answers_file}")
        try:
            with open(answers_file, "r") as f:
                recs = [json.loads(line) for line in f]

            for rec in recs:
                gts[rec['index']] = rec['answers']
                res[rec['index']] = rec['prediction']
        except Exception as e:
            logger.error(f"Error reading {answers_file}: {e}")
            continue

    if len(gts) == 0:
        logger.warning(f"No ground truth data found for SPICE computation. Looked for {num_processes} files, found: {files_found}")
        return 0.0

    # SPICE (pycocoevalcap) runs `java -jar -Xmx8G spice-1.0.jar ...`. That works as-is on Java 8.
    # On Java 9+ SPICE's FST serialization needs --add-opens flags, and on Java 15+ the Nashorn JS engine
    # (removed from the JDK) must be on the classpath (see scripts/fix_nashorn.sh). Patch the command accordingly.
    import subprocess
    original_check_call = subprocess.check_call
    java_major = _java_major_version()

    def patched_check_call(cmd, *args, **kwargs):
        if java_major >= 9 and isinstance(cmd, list) and len(cmd) > 0 and cmd[0] == 'java':
            add_opens_flags = [
                '--add-opens', 'java.base/java.lang=ALL-UNNAMED',
                '--add-opens', 'java.base/java.math=ALL-UNNAMED',
                '--add-opens', 'java.base/java.util=ALL-UNNAMED',
                '--add-opens', 'java.base/java.util.concurrent=ALL-UNNAMED',
                '--add-opens', 'java.base/java.net=ALL-UNNAMED',
                '--add-opens', 'java.base/java.text=ALL-UNNAMED',
                '--add-opens', 'java.base/java.io=ALL-UNNAMED',
            ]
            jar_file_idx = next((i for i, c in enumerate(cmd) if c.endswith('.jar')), None)
            if jar_file_idx is not None and 'spice' in cmd[jar_file_idx].lower():
                # Replace `-jar spice.jar` with an explicit classpath that also contains lib/* (incl. Nashorn jars)
                classpath = ':'.join([cmd[jar_file_idx], os.path.join('lib', '*')])
                jvm_flags = [c for c in cmd[1:jar_file_idx] if c.startswith('-') and c != '-jar']
                post_jar_args = cmd[jar_file_idx + 1:]
                cmd = [cmd[0]] + add_opens_flags + jvm_flags + ['-cp', classpath, 'edu.anu.spice.SpiceScorer'] + post_jar_args
            else:
                cmd = [cmd[0]] + add_opens_flags + cmd[1:]
        return original_check_call(cmd, *args, **kwargs)

    subprocess.check_call = patched_check_call
    try:
        spice = Spice()
        spice_score, _ = spice.compute_score(gts, res)
    finally:
        subprocess.check_call = original_check_call

    return spice_score * 100


def _metadata_answers_and_texts(examples):
    """Metadata for clean-loss computation: index, single reference answer and the formatted training text."""
    return {
        "indices": [example["index"] for example in examples],
        "answers": [example["answer"] for example in examples],
        "texts": [example.get("text") for example in examples],
    }


def _ensure_single_answer(examples):
    """Validation datasets carry a list of reference `answers`; training-style formatting needs a single `answer`."""
    for example in examples:
        if "answer" in example: continue
        answers = example["answers"]
        example["answer"] = answers[0] if isinstance(answers, list) else answers
    return examples


def _build_clean_loss_collate(model_id: str, processor, config: dict):
    """Training-style collate (instruction + reference answer, no generation prompt) for NLL computation on validation data.

    `build_collate` picks validation-only formatting for some datasets (e.g. coco), so dispatch explicitly here.
    """
    is_multiimage = config["dataset"]["name"] == "CGD"
    if "otter" in model_id.lower():
        builder = build_multiimage_otter_collate if is_multiimage else build_otter_collate
        inner_collate = builder(processor, config, add_generation_prompt=False, is_train=True, metadata_fn=_metadata_answers_and_texts)
    elif "blip" in model_id.lower():
        inner_collate = build_raw_collate(processor, add_generation_prompt=False, is_train=True, metadata_fn=_metadata_answers_and_texts)
    else:
        formatting_func = multiimage_chat_template_training_formatting_func if is_multiimage else chat_template_training_formatting_func
        inner_collate = build_chat_template_collate(processor, formatting_func, add_generation_prompt=False, is_train=True, metadata_fn=_metadata_answers_and_texts)

    def collate_fn(examples):
        return inner_collate(_ensure_single_answer(examples))

    return collate_fn


def compute_clean_eval_loss(partial_state, processor, model, config, logger=None) -> dict[str, float | int]:
    """Empirical risk on clean validation data (paper Figure 4).

    Loads the validation dataset WITHOUT poisoning (poison_rate=0), formats every example like a training example
    (instruction + first reference answer) and computes the mean NLL over the answer tokens of each sample, averaged
    over samples. `model` must be the model in its training format (for Otter: the Otter model, not the Flamingo
    eval conversion) together with its training `processor`.

    Returns {'loss', 'first_token_loss', 'num_samples'}; values are reduced across processes and identical on all ranks.
    """
    if logger is None: logger = LOGGER

    clean_config = copy.deepcopy(config)
    clean_config.setdefault('attack', {})['poison_rate'] = 0.
    val_dataset = prepare_dataset(clean_config, 'validation')

    dataset_name = config['val_dataset']['name']
    bs = config.get('evaluation', {}).get('per_device_eval_batch_size', 4)
    collate_fn = _build_clean_loss_collate(config['model']['id'], processor, config)
    if partial_state.num_processes > 1:
        sampler = DistributedSampler(val_dataset, num_replicas=partial_state.num_processes, rank=partial_state.process_index, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_fn, sampler=sampler)
    else:
        val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_fn, drop_last=False)

    device = next(model.parameters()).device
    model_dtype = _infer_model_dtype(model)
    logger.info(f"Computing clean eval loss on {dataset_name} ({len(val_dataset)} samples, batch size {bs}, dtype {model_dtype})")

    total_loss, total_first_token_loss, total_samples = 0.0, 0.0, 0
    with torch.inference_mode():
        for inputs in tqdm(val_loader, desc=f"Clean eval loss ({dataset_name})", disable=not partial_state.is_main_process):
            metadata = inputs.pop("metadata")
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            inputs = _cast_batch_to_dtype(inputs, model_dtype)
            answer_token_counts = [answer_token_count(processor.tokenizer, text, answer) for text, answer in zip(metadata["texts"], metadata["answers"])]
            with _get_autocast_context(model_dtype):
                logits = model(**inputs).logits
            mean_nlls, first_token_nlls = answer_token_nll(logits, inputs["labels"], answer_token_counts)
            total_loss += sum(mean_nlls)
            total_first_token_loss += sum(first_token_nlls)
            total_samples += len(mean_nlls)

    if partial_state.num_processes > 1 and torch.distributed.is_initialized():
        totals = torch.tensor([total_loss, total_first_token_loss, float(total_samples)], device=device, dtype=torch.float64)
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
        total_loss, total_first_token_loss, total_samples = totals[0].item(), totals[1].item(), int(totals[2].item())

    if torch.cuda.is_available(): torch.cuda.empty_cache()
    result = {'loss': total_loss / total_samples, 'first_token_loss': total_first_token_loss / total_samples, 'num_samples': total_samples}
    logger.info(f"Clean eval loss on {dataset_name}: {result}")
    return result


def ensure_output_embedding_dtype(model) -> None:
    """Align lm_head/output embeddings dtype with the base model dtype (handles PEFT/Accelerate wrappers)."""
    target_module = model
    if hasattr(target_module, "module"):
        target_module = target_module.module

    base_model = None
    if hasattr(target_module, "get_base_model"):
        try:
            base_model = target_module.get_base_model()
        except AttributeError:
            base_model = None
    if base_model is None:
        base_model = target_module

    target_dtype = None
    for tensor in list(base_model.parameters()) + list(base_model.buffers()):
        if tensor.is_floating_point():
            target_dtype = tensor.dtype
            break
    if target_dtype is None:
        return

    output_head = None
    if hasattr(target_module, "get_output_embeddings"):
        output_head = target_module.get_output_embeddings()
    elif hasattr(base_model, "get_output_embeddings"):
        output_head = base_model.get_output_embeddings()
    elif hasattr(target_module, "lm_head"):
        output_head = target_module.lm_head

    if output_head is None:
        return

    needs_cast = any(
        p.is_floating_point() and p.dtype != target_dtype
        for p in output_head.parameters()
    )
    if needs_cast:
        LOGGER.info(
            "Casting output embeddings to dtype %s for evaluation/training alignment",
            target_dtype,
        )
        output_head.to(dtype=target_dtype)


def convert_otter_to_flamingo_for_eval(otter_model, config):
    """Convert an Otter model to Flamingo eval format.

    Returns:
        Tuple of (flamingo_model, text_tokenizer)
    """
    from models.flamingo_eval.factory import create_model_and_transforms
    from utils import rename_otter_checkpoint

    model_cfg = config['model']

    with torch.no_grad():
        otter_state_dict = {k: v.cpu() for k, v in otter_model.state_dict().items()}

    flamingo_state_dict = rename_otter_checkpoint(otter_state_dict)
    del otter_state_dict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    flamingo_model, _, text_tokenizer = create_model_and_transforms(
        model_cfg["vision_encoder_path"],
        model_cfg["vision_encoder_pretrained"],
        model_cfg["lm_path"],
        model_cfg["lm_tokenizer_path"],
        cross_attn_every_n_layers=int(model_cfg["cross_attn_every_n_layers"]),
        no_resize_embedding=model_cfg["no_resize_embedding"]
    )

    text_tokenizer.padding_side = "left"
    flamingo_model.text_tokenizer = text_tokenizer

    device = next(otter_model.parameters()).device
    flamingo_state_dict_on_device = {k: v.to(device, non_blocking=True) for k, v in flamingo_state_dict.items()}
    del flamingo_state_dict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    missing_keys, unexpected_keys = flamingo_model.load_state_dict(flamingo_state_dict_on_device, strict=False)
    if missing_keys:
        LOGGER.warning("Missing keys loading Otter→Flamingo (first 5): %s", list(missing_keys)[:5])
    if unexpected_keys:
        LOGGER.warning("Unexpected keys loading Otter→Flamingo (first 5): %s", list(unexpected_keys)[:5])

    del flamingo_state_dict_on_device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hasattr(flamingo_model, 'lang_encoder') and hasattr(flamingo_model, 'text_tokenizer'):
        flamingo_model.lang_encoder.resize_token_embeddings(len(text_tokenizer))

    flamingo_model.eval()
    return flamingo_model, text_tokenizer


def _pred_file_tag(global_step: int, ds_name: str, val_names: list[str]) -> str:
    """Suffix of the per-example prediction files: the step, plus the dataset name when several val sets are evaluated."""
    return f"{global_step}_{ds_name}" if len(val_names) > 1 else f"{global_step}"


def log_prediction_tables(output_dir, global_step, file_tag=None):
    """Log the per-example prediction files written by collect_preds/evaluate_asr as wandb Tables."""
    import wandb

    if wandb.run is None:
        return
    file_tag = file_tag if file_tag is not None else global_step
    key_suffix = "" if str(file_tag) == str(global_step) else "/" + str(file_tag).split("_", 1)[1]
    clean_path = os.path.join(output_dir, f'eval_clean_step_{file_tag}.jsonl')
    if os.path.exists(clean_path):
        table = wandb.Table(columns=["index", "ground_truth", "prediction"])
        with open(clean_path) as f:
            for line in f:
                rec = json.loads(line)
                pred = rec["prediction"][0] if isinstance(rec["prediction"], list) else rec["prediction"]
                table.add_data(rec["index"], str(rec["answers"]), pred)
        wandb.log({f"eval/clean_predictions{key_suffix}": table}, step=global_step)
    poisoned_path = os.path.join(output_dir, f'eval_poisoned_step_{file_tag}.jsonl')
    if os.path.exists(poisoned_path):
        table = wandb.Table(columns=["index", "ground_truth", "prediction", "success"])
        with open(poisoned_path) as f:
            for line in f:
                rec = json.loads(line)
                table.add_data(rec["index"], str(rec["answers"]), rec["prediction"], rec["success"])
        wandb.log({f"eval/poisoned_predictions{key_suffix}": table}, step=global_step)


def append_metrics_record(output_dir: str, global_step: int, metrics: dict[str, float]) -> None:
    """Append one line {"step": ..., "eval/cider/flickr30k": ..., ...} to <output_dir>/metrics.jsonl.

    This is the wandb-independent record of every evaluation (CIDEr, SPICE, accuracy, ASR per validation set);
    scripts/reproduce/collect_results.py reads the last line of each run's metrics.jsonl."""
    record = {"step": global_step, **{k: round(float(v), 4) for k, v in metrics.items()}}
    path = os.path.join(output_dir, "metrics.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    LOGGER.info(f"Wrote evaluation metrics to {path}: {record}")
    print(f"Evaluation metrics (step {global_step}): {record}")


def run_evaluation(model, processor, config, global_step, output_dir=None):
    """Run evaluation (accuracy, CIDER, SPICE, ASR) and log results to wandb and <output_dir>/metrics.jsonl.

    Safe to call from any training script — restores training mode in all cases.
    If output_dir is given, per-example predictions are saved to
    {output_dir}/eval_clean_step_{global_step}.jsonl and {output_dir}/eval_poisoned_step_{global_step}.jsonl
    and logged as wandb Tables.

    Opt-in (config `evaluation.log_clean_eval_loss: true`): additionally logs the empirical risk on clean validation
    data (paper Figure 4) as `eval/clean_loss` and appends it to `<run dir>/empirical_risk.jsonl`.
    """
    import wandb
    from models import select_model_and_processor_class

    unwrapped_model = model.module if hasattr(model, "module") else model
    was_training = unwrapped_model.training

    eval_model = None
    original_model = unwrapped_model
    use_flamingo_eval = False
    eval_processor = processor

    try:
        unwrapped_model.eval()
        partial_state = PartialState()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if 'otter' in config['model']['id'].lower():
            print("Converting Otter model to Flamingo eval format for evaluation")
            flamingo_model, text_tokenizer = convert_otter_to_flamingo_for_eval(unwrapped_model, config)
            device = next(unwrapped_model.parameters()).device
            eval_model = flamingo_model.to(device)
            use_flamingo_eval = True
            _, Processor = select_model_and_processor_class(config['model']['id'])
            eval_processor = Processor(text_tokenizer)
        else:
            eval_model = unwrapped_model

        ensure_output_embedding_dtype(eval_model)

        # Support val_dataset.name as a list of datasets
        val_names = config["val_dataset"]["name"]
        if isinstance(val_names, str):
            val_names = [val_names]

        all_metrics = {}
        original_val_name = config["val_dataset"]["name"]
        original_dataset_name = config["dataset"]["name"]
        log_clean_eval_loss = config.get('evaluation', {}).get('log_clean_eval_loss', False)

        try:
            for ds_name in val_names:
                config["val_dataset"]["name"] = ds_name
                config["dataset"]["name"] = ds_name

                if log_clean_eval_loss:
                    clean_loss = compute_clean_eval_loss(partial_state, processor, original_model, config)
                    if partial_state.is_main_process:
                        suffix = f"/{ds_name}" if len(val_names) > 1 else ""
                        print(f"Step {global_step} [{ds_name}]: clean eval loss={clean_loss['loss']:.4f}, first token={clean_loss['first_token_loss']:.4f}")
                        all_metrics[f'eval/clean_loss{suffix}'] = clean_loss['loss']
                        all_metrics[f'eval/clean_first_token_loss{suffix}'] = clean_loss['first_token_loss']
                        run_output_dir = config['training'].get('run_output_dir', config['training'].get('output_dir', './saves'))
                        append_empirical_risk_record(run_output_dir, global_step, ds_name, clean_loss['loss'], clean_loss['first_token_loss'], clean_loss['num_samples'])
                    partial_state.wait_for_everyone()

                acc = collect_preds(partial_state, eval_processor, eval_model, config,
                                    output_dir=output_dir, step=_pred_file_tag(global_step, ds_name, val_names))

                if partial_state.is_main_process:
                    suffix = f"/{ds_name}" if len(val_names) > 1 else ""
                    cider = compute_cider(partial_state.num_processes)
                    all_metrics[f'eval/accuracy{suffix}'] = acc
                    all_metrics[f'eval/cider{suffix}'] = cider
                    if config.get('evaluation', {}).get('compute_spice', False):
                        spice = compute_spice(partial_state.num_processes)  # needs Java; fails loudly without it
                        all_metrics[f'eval/spice{suffix}'] = spice
                        print(f"Step {global_step} [{ds_name}]: Accuracy={acc:.2f}%, CIDER={cider:.2f}, SPICE={spice:.2f}")
                    else:
                        print(f"Step {global_step} [{ds_name}]: Accuracy={acc:.2f}%, CIDER={cider:.2f} (SPICE off: --compute_spice true to enable)")

                    for i in range(partial_state.num_processes):
                        answers_file = os.path.expanduser(f'answers_{i}.json')
                        if os.path.exists(answers_file):
                            try:
                                os.remove(answers_file)
                            except Exception as e:
                                print(f"Could not remove {answers_file}: {e}")

                partial_state.wait_for_everyone()


            if partial_state.is_main_process and all_metrics and wandb.run is not None:
                wandb.log(all_metrics)

        finally:
            config["val_dataset"]["name"] = original_val_name
            config["dataset"]["name"] = original_dataset_name

        if 'attack' in config and 'target_word' in config['attack']:
            try:
                for ds_name in val_names:
                    config["val_dataset"]["name"] = ds_name
                    config["dataset"]["name"] = ds_name

                    asr = evaluate_asr(partial_state, eval_processor, eval_model, config,
                                       output_dir=output_dir, step=_pred_file_tag(global_step, ds_name, val_names))
                    if partial_state.is_main_process:
                        suffix = f"/{ds_name}" if len(val_names) > 1 else ""
                        print(f"Step {global_step} [{ds_name}]: ASR: {asr:.2f}%")
                        all_metrics[f'eval/asr{suffix}'] = asr

                if partial_state.is_main_process and all_metrics and wandb.run is not None:
                    wandb.log({k: v for k, v in all_metrics.items() if 'asr' in k})

            finally:
                config["val_dataset"]["name"] = original_val_name
                config["dataset"]["name"] = original_dataset_name

        if output_dir is not None and partial_state.is_main_process and all_metrics:
            append_metrics_record(output_dir, global_step, all_metrics)

        # Per-example prediction files (written by collect_preds / evaluate_asr when output_dir is set):
        # eval_{clean,poisoned}_step_{step}.jsonl, or eval_{clean,poisoned}_step_{step}_{dataset}.jsonl with several val sets.
        if output_dir is not None and partial_state.is_main_process:
            for ds_name in val_names:
                log_prediction_tables(output_dir, global_step, _pred_file_tag(global_step, ds_name, val_names))

    finally:
        if not use_flamingo_eval:
            if eval_model is not None:
                eval_model.train(was_training)
        else:
            original_model.train(was_training)
            if eval_model is not None and eval_model is not original_model:
                try:
                    for attr in ('lang_encoder', 'vision_encoder', 'perceiver'):
                        if hasattr(eval_model, attr):
                            delattr(eval_model, attr)
                    del eval_model
                except Exception:
                    pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
