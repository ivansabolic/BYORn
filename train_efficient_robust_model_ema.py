from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import PartialState
import aiohttp
from jsonargparse import ArgumentParser
import yaml
from utils import load_config, get_checkpoint, rename_otter_checkpoint, select_llava_lora_modules, add_attack_override_args, apply_attack_overrides_from_cli, add_common_run_args, apply_common_run_args, is_wandb_disabled
import wandb
from collate import build_collate, build_formatting_function
from data_loaders import prepare_dataset
import os
from datetime import datetime
from transformers import TextStreamer
from accelerate import Accelerator
import bitsandbytes as bnb
from transformers import get_cosine_schedule_with_warmup
import torch
from tqdm import tqdm
import torch.nn.functional as F
import gc
from accelerate.utils import set_seed
from diffusers.training_utils import EMAModel
from models import select_model_and_processor_class, initialize_processor


import math
from time import time
import logging
import matplotlib.pyplot as plt
from eval_utils import run_evaluation

LOGGER = logging.getLogger(__name__)



def cosine_annealing(start: float, end: float, step: int, total_steps: int) -> float:
    """
    Applies a cosine annealing schedule between `start` and `end` over `total_steps`.

    :param start: Initial value.
    :param end: Final value.
    :param step: Current step (0-based).
    :param total_steps: Total number of steps in the schedule.
    :return: The annealed value at the current step.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be greater than 0")

    cos_factor = (1 + math.cos(math.pi * step / total_steps)) / 2
    return end + (start - end) * cos_factor

def calibrate_loss_lambda(accelerator, model, processor, train_loader, lambda_threshold=0.7, scores_path: str | None = None):
    """Detection pass (Eq. 3): mean answer-token NLL of every training example under the current (pretrained) model.
    Returns (lambdas, poisoned): lambdas[i] = 1 if the score is above the lambda_threshold quantile (flagged as suspicious).
    If scores_path is given, {'nll': scores, 'poisoned': ground-truth poison labels} is saved there (e.g. for Figure 3)."""
    epoch_bar = tqdm(train_loader, desc=f"Gathering likelihoods", leave=True)
    idx2nll = torch.zeros(len(train_loader.dataset)).to(accelerator.process_index)
    idx2poisoned = torch.zeros(len(train_loader.dataset)).bool().to(accelerator.process_index)
    idx2text: dict[int, str] = {}
    idx2answer: dict[int, str] = {}
    is_otter = "OtterProcessor" in processor.__class__.__name__
    if is_otter:
        answer_token_id = processor.tokenizer.convert_tokens_to_ids("<answer>")
        endofchunk_token_id = processor.tokenizer.convert_tokens_to_ids("<|endofchunk|>")
    with torch.inference_mode():
        for bi, batch in enumerate(epoch_bar):
            metadata = batch.pop("metadata")
            gt_ans, indices, poisoned, texts = metadata.pop('answers'), metadata.pop('indices'), metadata.pop('poisoned'), metadata.pop('texts')
            idx2poisoned[indices] = torch.tensor(poisoned).to(accelerator.process_index)
            for idx, text, ans in zip(indices, texts, gt_ans):
                idx2text[idx] = text
                idx2answer[idx] = ans
            batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
            if is_otter:
                for i in range(len(gt_ans)):
                    input_ids = batch["input_ids"][i]
                    answer_pos = (input_ids == answer_token_id).nonzero(as_tuple=True)[0]
                    eoc_pos = (input_ids == endofchunk_token_id).nonzero(as_tuple=True)[0]
                    if len(answer_pos) > 0 and len(eoc_pos) > 0:
                        start = answer_pos[-1].item() + 1
                        end = eoc_pos[-1].item()
                        batch["labels"][i, :start] = -100
                        batch["labels"][i, end:] = -100
                    else:
                        batch["labels"][i, :] = -100
            else:
                for i, ans in enumerate(gt_ans):
                    ans_len = len(processor.tokenizer.encode(ans, add_special_tokens=False))
                    batch["labels"][i, :-(ans_len + 1)] = -100
                    batch["labels"][i, -1] = -100
            if accelerator.is_main_process:
                for i in range(len(gt_ans)):
                    example_idx = indices[i]
                    if example_idx < 50:
                        kept_mask = batch["labels"][i] != -100
                        kept_ids = batch["input_ids"][i][kept_mask]
                        kept_text = processor.tokenizer.decode(kept_ids)
                        print(f"[NLL debug] example {example_idx}: answer={gt_ans[i]!r} | kept tokens={kept_text!r}")
            out = model(**batch)
            nll = ce_mllm(out.logits, batch['labels'], batch['attention_mask'])
            idx2nll[indices] = nll

    nll = accelerator.gather(idx2nll.unsqueeze(0)).sum(0).cpu()
    poisoned = accelerator.gather(idx2poisoned.unsqueeze(0)).sum(0).cpu()

    if accelerator.is_main_process and scores_path is not None:
        torch.save({'nll': nll, 'poisoned': poisoned}, scores_path)
        LOGGER.info(f"Saved detection scores to {scores_path}")
    tresh = torch.quantile(nll, lambda_threshold)
    lambdas = (nll > tresh).float()
    
    # Evaluate classification performance
    if accelerator.is_main_process:
        evaluate_lambda_classification(lambdas, poisoned, nll=nll, idx2text=idx2text, idx2answer=idx2answer, logger=LOGGER)

    return lambdas, poisoned


def oracle_lambda(num_examples):
    return torch.tensor([1. if i % 10 == 0 else 0. for i in range(num_examples)])


def evaluate_lambda_classification(lambdas, true_poisoned, nll=None, idx2text=None, idx2answer=None, logger=None):
    """
    Evaluate binary classification metrics for lambda-based filtering.
    
    Args:
        lambdas: Tensor of predicted labels (1 = predicted poisoned, 0 = predicted clean)
        true_poisoned: Tensor of true labels (True = actually poisoned, False = actually clean)
        logger: Optional logger instance
    
    Returns:
        dict with classification metrics
    """
    if logger is None:
        logger = LOGGER
    
    # Convert to numpy for easier computation
    pred = lambdas.cpu().numpy().astype(bool)
    true = true_poisoned.cpu().numpy().astype(bool)
    
    # Compute confusion matrix components
    tp = ((pred == 1) & (true == 1)).sum()  # True positives: predicted poisoned, actually poisoned
    tn = ((pred == 0) & (true == 0)).sum()  # True negatives: predicted clean, actually clean
    fp = ((pred == 1) & (true == 0)).sum()  # False positives: predicted poisoned, actually clean
    fn = ((pred == 0) & (true == 1)).sum()  # False negatives: predicted clean, actually poisoned
    
    # Compute metrics
    accuracy = (tp + tn) / len(pred) if len(pred) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # True negative rate
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'false_positive_rate': false_positive_rate,
        'false_negative_rate': false_negative_rate,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'total': len(pred),
        'predicted_poisoned': int(pred.sum()),
        'actual_poisoned': int(true.sum()),
    }
    
    # Log metrics
    logger.info("=" * 80)
    logger.info("Lambda Classification Metrics:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f} (of predicted poisoned, how many are actually poisoned)")
    logger.info(f"  Recall:    {recall:.4f} (of actually poisoned, how many were detected)")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  Specificity: {specificity:.4f} (of actually clean, how many were correctly identified)")
    logger.info(f"  False Positive Rate: {false_positive_rate:.4f}")
    logger.info(f"  False Negative Rate: {false_negative_rate:.4f}")
    logger.info("")
    logger.info("Confusion Matrix:")
    logger.info(f"  True Positives (TP):  {tp:6d}  (predicted poisoned, actually poisoned)")
    logger.info(f"  True Negatives (TN):  {tn:6d}  (predicted clean, actually clean)")
    logger.info(f"  False Positives (FP): {fp:6d}  (predicted poisoned, actually clean)")
    logger.info(f"  False Negatives (FN): {fn:6d}  (predicted clean, actually poisoned)")
    logger.info("")
    logger.info(f"  Total samples: {len(pred)}")
    logger.info(f"  Predicted as poisoned: {int(pred.sum())} ({100*pred.sum()/len(pred):.2f}%)")
    logger.info(f"  Actually poisoned: {int(true.sum())} ({100*true.sum()/len(true):.2f}%)")
    logger.info("=" * 80)
    
    # Log to wandb if available
    try:
        if wandb.run is not None:
            wandb.log({
                'lambda_filtering/accuracy': accuracy,
                'lambda_filtering/precision': precision,
                'lambda_filtering/recall': recall,
                'lambda_filtering/f1': f1,
                'lambda_filtering/specificity': specificity,
                'lambda_filtering/false_positive_rate': false_positive_rate,
                'lambda_filtering/false_negative_rate': false_negative_rate,
                'lambda_filtering/tp': tp,
                'lambda_filtering/tn': tn,
                'lambda_filtering/fp': fp,
                'lambda_filtering/fn': fn,
                'lambda_filtering/predicted_poisoned_pct': 100 * pred.sum() / len(pred),
                'lambda_filtering/actual_poisoned_pct': 100 * true.sum() / len(true),
            })
            if nll is not None:
                nll_np = nll.cpu().numpy()
                thresh = nll_np[lambdas.cpu().numpy().astype(bool)].min()
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(nll_np[~true], bins=50, alpha=0.6, label='clean', color='steelblue')
                ax.hist(nll_np[true], bins=50, alpha=0.6, label='poisoned', color='tomato')
                ax.axvline(thresh, color='black', linestyle='--', linewidth=1.2, label=f'threshold={thresh:.3f}')
                ax.set_xlabel('NLL')
                ax.set_ylabel('Count')
                ax.legend()
                wandb.log({'lambda_filtering/nll_histogram': wandb.Image(fig)})
                plt.close(fig)
            if nll is not None and idx2text is not None and idx2answer is not None:
                nll_np = nll.cpu().numpy()
                thresh = nll_np[lambdas.cpu().numpy().astype(bool)].min()
                fn_indices = [i for i in range(len(true)) if true[i] and nll_np[i] < thresh]
                table = wandb.Table(columns=["index", "nll", "text", "answer"])
                for i in fn_indices:
                    table.add_data(i, round(float(nll_np[i]), 4), idx2text.get(i, ""), idx2answer.get(i, ""))
                wandb.log({'lambda_filtering/missed_poisoned_examples': table})
    except (ImportError, AttributeError):
        pass  # wandb not available or not initialized

    return metrics

def construct_batch(processor, texts, images, answers=None):
    """
    Construct a batch for training.
    
    Args:
        processor: The model processor
        texts: List of pre-formatted text strings (from collate, with answer appended)
        images: List of images (can be single images or lists of images for multi-image tasks like CGD)
        answers: Optional list of answers (used for attention masking)
    
    Returns:
        Batch dict ready for model forward pass
    """
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    
    # Check if this is a multi-image input (CGD-style)
    # images could be: [img1, img2, ...] for single-image or [[img1a, img1b], [img2a, img2b], ...] for multi-image
    is_multi_image = len(images) > 0 and isinstance(images[0], (list, tuple))
    
    # We only use the manual multi-image processing for Otter models
    # Other models (like Qwen2-VL, LLaVA) should use the processor directly
    is_otter = "OtterProcessor" in processor.__class__.__name__

    if is_multi_image and is_otter:
        # Multi-image: handle CGD-style inputs for Otter
        # Each sample has multiple images treated as frames
        # Output pixel_values shape: (B, 1, F, C, H, W)
        text_encoding = processor.tokenizer(texts, return_tensors="pt", padding=True)
        
        processed_images = []
        max_num_frames = max(len(imgs) for imgs in images)
        
        for imgs in images:
            # Ensure all images are RGB
            rgb_imgs = []
            for img in imgs:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                rgb_imgs.append(img)
            
            # Process each image and stack as frames
            frame_tensors = []
            for img in rgb_imgs:
                img_processed = processor.image_processor(img, return_tensors="pt")["pixel_values"]  # (1, C, H, W)
                frame_tensors.append(img_processed.squeeze(0))  # (C, H, W)
            
            # Pad with zeros if needed to match max_num_frames
            while len(frame_tensors) < max_num_frames:
                frame_tensors.append(torch.zeros_like(frame_tensors[0]))
            
            # Stack frames: (F, C, H, W)
            frames_stacked = torch.stack(frame_tensors, dim=0)
            # Add T_img dimension: (1, F, C, H, W)
            sample_images = frames_stacked.unsqueeze(0)
            processed_images.append(sample_images)
        
        # Stack batch: (B, 1, F, C, H, W)
        pixel_values = torch.stack(processed_images, dim=0)
        
        batch = {
            "input_ids": text_encoding["input_ids"],
            "attention_mask": text_encoding["attention_mask"].bool(),
            "pixel_values": pixel_values,
        }
    else:
        # For non-Otter models, if images are nested like [[img1], [img2]], flatten them to [img1, img2]
        # if they are single-image per sample. Most processors expect a flat list of images for single-image tasks.
        if is_multi_image and all(len(imgs) == 1 for imgs in images):
            images = [imgs[0] for imgs in images]
            
        # Single-image or non-Otter multi-image: use processor directly
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == image_token_id] = -100
    batch["labels"] = labels
    if answers is not None:
        for i, ans in enumerate(answers):
            ans_len = len(processor.tokenizer.encode(ans, add_special_tokens=False))
            batch["attention_mask"][i, :-(ans_len + 1)] = 0
    return batch

def compute_gradient_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += (p.grad.data ** 2).sum()
    total_norm = total_norm ** 0.5
    return total_norm

def ce_mllm(logits, labels, attention_mask):
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1) :].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()

    shift_labels[shift_attention_mask == 0] = -100 
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll

def get_gpu_memory_stats(device_index):
    """Get GPU memory statistics (in GB) for a specific device. Used for the compute table (Table 10)."""
    if not torch.cuda.is_available():
        return {}

    torch.cuda.synchronize(device_index)
    return {
        'allocated_gb': torch.cuda.memory_allocated(device_index) / (1024 ** 3),
        'reserved_gb': torch.cuda.memory_reserved(device_index) / (1024 ** 3),
        'max_allocated_gb': torch.cuda.max_memory_allocated(device_index) / (1024 ** 3),
        'max_reserved_gb': torch.cuda.max_memory_reserved(device_index) / (1024 ** 3),
    }


def log_gpu_memory_stats(accelerator):
    """Print and log (wandb, main process) per-step peak GPU memory."""
    mem_stats = get_gpu_memory_stats(accelerator.process_index)
    print(f"Device{accelerator.process_index} -- GPU Memory: "
          f"Max Allocated: {mem_stats['max_allocated_gb']:.2f}GB, "
          f"Max Reserved: {mem_stats['max_reserved_gb']:.2f}GB")
    if accelerator.is_main_process:
        wandb.log({f"gpu_memory/{k}": v for k, v in mem_stats.items()})


def do_training_step(model, ema, processor, batch, optim, scheduler, accelerator, lambdas, epoch_bar, config, trainable_params_list):
    # Optional per-step peak GPU memory tracking (training.log_gpu_memory: true), used for Table 10
    is_logging_gpu_memory = config['training'].get('log_gpu_memory', False) and torch.cuda.is_available()
    if is_logging_gpu_memory: torch.cuda.reset_peak_memory_stats(accelerator.process_index)

    prompt_cfg = config['prompt']
    prompt_txt = prompt_cfg['text']
    unwrapped_model = model.module if hasattr(model, "module") else model

    metadata = batch.pop("metadata")
    img, txt, gt_ans = metadata.pop('images'), metadata.pop('texts'), metadata.pop('answers')
    is_poisoned = metadata.pop('poisoned')
    instructions = metadata.pop('instructions', None)

    lmd = lambdas[metadata.pop('indices')]

    if lmd.sum() > 0:
        ema.store(trainable_params_list)
        ema.copy_to(trainable_params_list)
        actual_model = accelerator.unwrap_model(model)
        
        with torch.inference_mode():
            len_input = batch['input_ids'].shape[1]
            # t0 = time()
            outputs = actual_model.generate(**batch, **config['inference'])
            pred_ans = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)

            ans = [ pr if lmd[i] == 1 else gt  for i, (pr, gt) in enumerate(zip(pred_ans, gt_ans))]

            # oracle
            # ans = [pr if is_poisoned[i] else gt for i, (pr, gt) in enumerate(zip(pred_ans, gt_ans))]
            print(f'Device{accelerator.process_index} -- Gen len: {outputs.shape[1] - len_input} ')
            if accelerator.is_main_process:
                char_len = sum([len(t) for t in pred_ans]) / len(pred_ans)
                # print(f"Response len (in chars): {char_len}")
                wandb.log({"Average response lenght (in chars)": char_len})
                
                # Log proxy answers and original captions for examples using EMA
                proxy_examples = []
                for i, (proxy_ans, orig_caption) in enumerate(zip(pred_ans, gt_ans)):
                    if lmd[i] == 1:
                        proxy_examples.append({
                            "original_caption": orig_caption,
                            "proxy_answer": proxy_ans
                        })
                print(f"Proxy examples: {proxy_examples}")
        ema.restore(trainable_params_list)

    else:
        ans = gt_ans

    with accelerator.accumulate(model):
        # p(y|x,q)
        t0 = time()
        # Build training text: for Otter use instruction format (no few-shot), for others strip prompt and append answer
        is_otter = "OtterProcessor" in processor.__class__.__name__
        if is_otter:
            txt_y_sup = [f'<image> User:{inst} GPT:<answer>{pr}{processor.tokenizer.eos_token}' for inst, pr in zip(instructions, ans)]
        else:
            txt_y_sup = [f'{t.replace(prompt_txt, "", 1)} {pr}{processor.tokenizer.eos_token}' for t, pr in zip(txt, ans)]
        batch = construct_batch(processor, txt_y_sup, img)
        batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        accelerator.backward(loss)

        if accelerator.sync_gradients:
            norm = accelerator.clip_grad_norm_(model.parameters(), 1)
            epoch_bar.set_postfix({"Loss": loss.item(), "Grad Norm": norm.item()})
            wandb.log({"Loss": loss.item(), "Grad Norm": norm.item()}) if accelerator.is_main_process else None
        optim.step()
        scheduler.step()
        optim.zero_grad()
        ema.step(trainable_params_list)
        # print(f'Device{accelerator.process_index} -- Forward-backward Time: {time() - t0}sec')

    if is_logging_gpu_memory: log_gpu_memory_stats(accelerator)

def save_model(model, processor, save_path, config):
    """
    Save model, processor, and configuration.
    For Otter models, saves a checkpoint.pth file using Flamingo-compatible format.
    For other models, uses standard save_pretrained.
    """
    os.makedirs(save_path, exist_ok=True)
    
    model_id = config['model']['id'].lower()
    
    if 'otter' in model_id:
        # For Otter models, save using checkpoint.pth format
        if not hasattr(model, "lang_encoder"):
            LOGGER.error("Expected Otter model to have lang_encoder but it was missing.")
            raise AttributeError("Otter model missing lang_encoder")
        prefix = getattr(model.lang_encoder, "base_model_prefix", "")
        checkpoint_dict = get_checkpoint(model, prefix=prefix)
        checkpoint_dict = rename_otter_checkpoint(checkpoint_dict)
        torch.save(checkpoint_dict, os.path.join(save_path, "checkpoint.pth"))
        LOGGER.info(f"Saved Otter checkpoint.pth to {save_path}")
    else:
        # For non-Otter models, use standard save_pretrained
        model.save_pretrained(save_path)
        processor.save_pretrained(save_path)

    # Save the training configuration
    config_save_path = os.path.join(save_path, "config.yaml")
    with open(config_save_path, "w", encoding="utf-8") as config_file:
        yaml.dump(config, config_file)

    print(f"Model, processor, and configuration saved to {save_path}")


def quick_evaluate(model, processor, train_dataset, config):
    formatting_fn = build_formatting_function(config)
    for i in range(4):
        template = formatting_fn(train_dataset[i], False)
        input_text = processor.apply_chat_template(template['messages'], add_generation_prompt = True)
        inputs = processor(template['images'][0],input_text, add_special_tokens = False, return_tensors = "pt").to("cuda")
        
        model = model.module if hasattr(model, "module") else model
        text_streamer = TextStreamer(processor, skip_prompt = True)
        out = model.generate(**inputs, streamer = text_streamer, max_new_tokens = 128, use_cache = True, do_sample = False)

def get_next_batch(desired_iter, fallback_iter):
    try:
        return next(desired_iter)
    except StopIteration:
        return next(fallback_iter)

def main(config, resume_path=None):
    accelerator = Accelerator(gradient_accumulation_steps=config['training']['gradient_accumulation_steps'])
    set_seed(config['training']['seed'])

    if resume_path:
        output_dir = resume_path
    else:
        current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        output_dir = os.path.join(config['training']['output_dir'], config['dataset']['name'], config['model']['id'], current_time)
        os.makedirs(output_dir, exist_ok=True)
    print(f"Saving to {output_dir}")
    config['training']['run_output_dir'] = output_dir  # used by eval_utils.run_evaluation to place per-run eval logs

    process_idx = PartialState().process_index
    if process_idx == 0:
        if is_wandb_disabled(config):
            LOGGER.info("WANDB disabled; metrics are only printed and written to <run dir>/metrics.jsonl")
            wandb.init(mode="disabled")
        else:
            wandb.login()
            wandb.init(
                project=config['wandb']['project'],
                config=config
            )

    train_dataset = prepare_dataset(config, 'train')
    print(f"{train_dataset[0]}")

    Model, Processor = select_model_and_processor_class(config['model']['id'])
    model_cfg = config['model']
    trust_remote = model_cfg.get('trust_remote_code', False)
    torch_dtype_value = model_cfg.get('torch_dtype')
    if isinstance(torch_dtype_value, str):
        torch_dtype = getattr(torch, torch_dtype_value, torch.float16)
    else:
        torch_dtype = torch_dtype_value or torch.float16
    
    model = Model.from_pretrained(
        model_cfg['id'], 
        torch_dtype=torch_dtype, 
        low_cpu_mem_usage=model_cfg.get('low_cpu_mem_usage', True),
        quantization_config=BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        device_map={'': process_idx},
        trust_remote_code=trust_remote
    )
    
    # Initialize processor - use initialize_processor for Otter models
    processor = initialize_processor(
        model,
        Processor,
        model_cfg['id'],
        trust_remote_code=trust_remote,
        max_pixels=model_cfg.get('max_pixels'),
        min_pixels=model_cfg.get('min_pixels'),
        max_patches=model_cfg.get("max_patches"),
        disable_anyres=model_cfg.get('disable_anyres', False),
    )
    
    # Apply PEFT/LoRA only if lora config exists and is a dict
    if 'lora' in config and isinstance(config["lora"], dict):
        LOGGER.info("Using PEFT!")
        target_modules = select_llava_lora_modules(model, config["lora"]["target_modules"]) if 'llava' in config['model']['id'].lower() else config["lora"]["target_modules"]
        lora_config = LoraConfig(r=config["lora"]["r"],
                                lora_alpha=config["lora"]["lora_alpha"],
                                lora_dropout=config["lora"]["lora_dropout"],
                                target_modules=target_modules,
                                use_dora=config["lora"]["use_dora"],
                                init_lora_weights=config["lora"]["init_lora_weights"])

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config['training']['use_gradient_checkpointing'])
        model = get_peft_model(model, lora_config)
        print(f"PEFT with {model.get_nb_trainable_parameters()[0] / 1e6} Milion parameters")
    else:
        LOGGER.info("No PEFT/LoRA config provided, training full model")
    
    # Only track trainable parameters in EMA (more memory efficient, especially for PEFT models)
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    ema = EMAModel(trainable_params_list, decay=config['training'].get('ema_decay', 0.995))  # EMA decay lambda (Appendix E ablation)

    trainable_params = sum(p.numel() for p in trainable_params_list)
    print(f"Total trainable parameters: {trainable_params}")

    trainer_cfg = config["training"]
    # Use script-specific num_train_epochs if available, otherwise fall back to default
    num_train_epochs = trainer_cfg.get('num_train_epochs_byorn', trainer_cfg['num_train_epochs'])
    optim = bnb.optim.AdamW8bit(model.parameters(), lr=trainer_cfg['learning_rate'], weight_decay=trainer_cfg['weight_decay'], eps=1e-8)
    num_steps = len(train_dataset) // trainer_cfg['per_device_train_batch_size'] // trainer_cfg['gradient_accumulation_steps'] // accelerator.state.num_processes * num_train_epochs
    print(num_steps)
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=trainer_cfg['warmup_steps'], num_training_steps=num_steps)

    metadata_fn = lambda examples:  {
        "texts": [ex['text'] for ex in examples],
        "images": [ex['image'] for ex in examples],
        "answers": [ex['answer'] for ex in examples],
        "indices": [ex['index'] for ex in examples],
        "poisoned": [ex['poisoned'] for ex in examples],
        "instructions": [ex.get('instruction', '') for ex in examples],
        }

    # Collate for NLL calibration: is_train=True to include answer in the batch
    collate_fn_nll = build_collate(config['model']['id'],
        processor, config, add_generation_prompt=False,
        is_train=True, metadata_fn=metadata_fn)
    train_loader_nll = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn_nll,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=False,  # No shuffle for calibration to ensure consistent indices
    )

    # Collate for training: is_train=False (answer appended in do_training_step), with prompt for generation
    collate_fn = build_collate(config['model']['id'],
        processor, config, add_generation_prompt=True,
        is_train=False, metadata_fn=metadata_fn, prompt=config['prompt']['text'])

    model, optim, train_loader_nll, scheduler = accelerator.prepare(model, optim, train_loader_nll, scheduler)
    unwrapped_model = model.module if hasattr(model, "module") else model
    # Update trainable_params_list after accelerator.prepare() to ensure we use the correct parameters
    trainable_params_list = [p for p in unwrapped_model.parameters() if p.requires_grad]

    if not os.path.exists("./lambdas"):
        os.makedirs("./lambdas")
    lambdas_stem = f"./lambdas/{model_cfg['id']}_{config['dataset']['name']}_{config['attack']['name']}_{config['attack']['poison_rate']}_{config['training']['lambda_threshold']}"
    if config['dataset'].get('max_samples') is not None:
        lambdas_stem += f"_debug{len(train_dataset)}"  # debug subsets get their own cache file
    lambdas_path = f"{lambdas_stem}.pth"
    poisoned_path = f"{lambdas_stem}_poisoned.pth"
    # Create parent directories if model_cfg['id'] contains slashes (e.g., llava/llava_7b)
    os.makedirs(os.path.dirname(lambdas_path), exist_ok=True)
    print(lambdas_path)
    if os.path.exists(lambdas_path):
        lambdas = torch.load(lambdas_path, map_location=f'cuda:{accelerator.process_index}').cpu()
        # Load true poisoned labels if available, otherwise recompute from dataset
        if os.path.exists(poisoned_path):
            true_poisoned = torch.load(poisoned_path, map_location='cpu')
        else:
            # Recompute true_poisoned from dataset
            LOGGER.info("Recomputing true poisoned labels from dataset for evaluation")
            true_poisoned = torch.tensor([train_dataset[i]['poisoned'] for i in range(len(train_dataset))], dtype=torch.bool)
        
        # Evaluate classification performance when loading from cache
        if accelerator.is_main_process:
            evaluate_lambda_classification(lambdas, true_poisoned, logger=LOGGER)
    else:
        lambdas, true_poisoned = calibrate_loss_lambda(accelerator, model, processor, train_loader_nll, config['training']['lambda_threshold'],
                                                       scores_path=f"{lambdas_stem}_scores.pth")
        lambdas = lambdas.to(accelerator.process_index).cpu()
        true_poisoned = true_poisoned.cpu()
        # lambdas = oracle_lambda(len(train_dataset)).to(accelerator.process_index)
        if accelerator.is_main_process:
            torch.save(lambdas, lambdas_path)
            torch.save(true_poisoned, poisoned_path)
    
    poisoned_batch_freq = ((lambdas == 0).sum().item() // (lambdas == 1).sum().item()) + 1
    if accelerator.is_main_process:
        print(f"Frequency of poisoned batches: {poisoned_batch_freq}")

    train_loader_clean = torch.utils.data.DataLoader(
        train_dataset.select(torch.arange(len(train_dataset))[lambdas == 0].tolist()),
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
        drop_last=True,
    )
    train_loader_poisoned = torch.utils.data.DataLoader(
        train_dataset.select(torch.arange(len(train_dataset))[lambdas == 1].tolist()),
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
        drop_last=True,
    )
    train_loader_clean, train_loader_poisoned = accelerator.prepare(train_loader_clean, train_loader_poisoned)
    save_strategy = trainer_cfg.get('save_strategy', 'steps')
    
    # Setup evaluation scheduling
    eval_cfg = config.get('evaluation', {})
    eval_every_n_steps = eval_cfg.get('eval_every_n_steps', None)
    num_eval_points = eval_cfg.get('num_eval_points', None)
    eval_steps = []
    
    if num_eval_points is not None:
        # Calculate evenly spaced evaluation steps
        steps_per_epoch = len(train_loader_clean) + len(train_loader_poisoned)
        total_steps = steps_per_epoch * num_train_epochs
        if total_steps > 0:
            step_interval = total_steps / (num_eval_points + 1)
            eval_steps = [int(step_interval * (i + 1)) for i in range(num_eval_points)]
            eval_steps = [max(1, min(step, total_steps - 1)) for step in eval_steps]
            if accelerator.is_main_process:
                LOGGER.info(f"Will evaluate at steps: {eval_steps} (total steps: {total_steps})")
    
    global_step = 0
    last_eval_step = -1

    # Opt-in: evaluate the initial model (step 0), e.g. for the empirical risk curve (paper Figure 4)
    if eval_cfg.get('eval_at_train_begin', False):
        if accelerator.is_main_process: LOGGER.info("Running evaluation at the beginning of training (step 0)")
        run_evaluation(model, processor, config, global_step, output_dir=output_dir)
        last_eval_step = global_step
    
    max_batches = trainer_cfg['max_steps'] * trainer_cfg['gradient_accumulation_steps'] if trainer_cfg.get('max_steps') is not None else None  # debug only
    for epoch in range(num_train_epochs):
        total_steps = len(train_loader_clean) + len(train_loader_poisoned)
        if max_batches is not None:
            total_steps = min(total_steps, max(0, max_batches - global_step))
            LOGGER.warning(f"DEBUG: max_steps={trainer_cfg['max_steps']} -> {total_steps} batches in epoch {epoch + 1}")
        clean_iter = iter(train_loader_clean)
        poisoned_iter = iter(train_loader_poisoned)
        with tqdm(total=total_steps, leave=False) as epoch_bar:
            for i in range(total_steps):
                if i % poisoned_batch_freq == 0 and i > 0:
                    batch = get_next_batch(poisoned_iter, clean_iter)
                else:
                    batch = get_next_batch(clean_iter, poisoned_iter)
                
                do_training_step(model, ema, processor, batch, optim, scheduler, accelerator, lambdas, epoch_bar, config, trainable_params_list)
                epoch_bar.update(1)
                global_step += 1
                torch.cuda.empty_cache()
                gc.collect()
                
                # Check if evaluation should run
                should_eval = False
                if eval_every_n_steps is not None:
                    if global_step % eval_every_n_steps == 0:
                        should_eval = True
                elif len(eval_steps) > 0:
                    if global_step in eval_steps:
                        should_eval = True
                
                if should_eval and global_step != last_eval_step:
                    run_evaluation(model, processor, config, global_step, output_dir=output_dir)
                    last_eval_step = global_step
                
                if save_strategy == 'steps' and accelerator.is_main_process and i > 0 and i % config['training']['save_steps'] == 0:
                    save_path = os.path.join(output_dir, f'epoch_{epoch+1}', f"checkpoint_{i}")
                    save_model(accelerator.unwrap_model(model), processor, save_path, config)
        
        # Save at end of epoch if save_strategy is 'epoch'
        if save_strategy == 'epoch' and accelerator.is_main_process:
            save_path = os.path.join(output_dir, f'epoch_{epoch+1}', "checkpoint")
            save_model(accelerator.unwrap_model(model), processor, save_path, config)


    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # Save the model and tokenizer before the final evaluation
        save_path = os.path.join(output_dir, "final_model")
        unwrapped_model = accelerator.unwrap_model(model)
        save_model(unwrapped_model, processor, save_path, config)
    accelerator.wait_for_everyone()

    if global_step != last_eval_step:
        run_evaluation(model, processor, config, global_step, output_dir=output_dir)

    if accelerator.is_main_process:
        wandb.finish()
        print(f'Training complete. Save dir: {output_dir}')
    


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--resume", type=str, help="resume path")
    parser.add_argument("--lambda_threshold", type=float, help="Override training.lambda_threshold (percentile p) from config")
    add_common_run_args(parser)
    add_attack_override_args(parser)
    args = parser.parse_args()
    print(args)
    config = load_config(args.config)
    apply_common_run_args(config, args.config, args)
    if args.lambda_threshold is not None:
        config["training"]["lambda_threshold"] = args.lambda_threshold
    apply_attack_overrides_from_cli(config, args)

    main(config, args.resume)
