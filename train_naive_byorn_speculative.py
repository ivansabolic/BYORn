"""
Naive BYORN with Speculative Decoding (Assisted Generation)

This is an ablation study comparing:
- Smart Batching: Separates clean/poisoned batches, skips generation for clean
- This file: Naive approach that generates for ALL batches, but uses speculative
  decoding (assisted_generation) to speed up generation

Supports LLaVA-OneVision models with smaller variants as draft models:
- Target: llava-hf/llava-onevision-qwen2-7b-ov-hf (7B)
- Assistant: llava-hf/llava-onevision-qwen2-0.5b-ov-hf (0.5B)

Note: Speculative decoding with VLMs may have limited support in HuggingFace.
If assisted_generation fails, the script falls back to standard generation.
"""

from transformers import BitsAndBytesConfig, LlavaOnevisionForConditionalGeneration, AutoProcessor
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import PartialState
from jsonargparse import ArgumentParser
import yaml
from utils import load_config, load_attack_config_from_cli, select_llava_lora_modules
import wandb
from collate import build_collate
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
from models import select_model_and_processor_class, initialize_processor, disable_onevision_anyres
import math
from time import time
import logging
from eval_utils import collect_preds, evaluate_asr, compute_cider

LOGGER = logging.getLogger(__name__)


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

    needs_cast = False
    for param in output_head.parameters():
        if param.is_floating_point() and param.dtype != target_dtype:
            needs_cast = True
            break

    if needs_cast:
        LOGGER.info(
            "Casting output embeddings to dtype %s for evaluation/training alignment",
            target_dtype,
        )
        output_head.to(dtype=target_dtype)


def cosine_annealing(start: float, end: float, step: int, total_steps: int) -> float:
    """
    Applies a cosine annealing schedule between `start` and `end` over `total_steps`.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be greater than 0")

    cos_factor = (1 + math.cos(math.pi * step / total_steps)) / 2
    return end + (start - end) * cos_factor


def calibrate_loss_lambda(accelerator, model, processor, train_loader, lambda_threshold=0.7):
    """Compute per-sample NLL to identify likely poisoned samples."""
    epoch_bar = tqdm(train_loader, desc="Gathering likelihoods", leave=True)
    idx2nll = torch.zeros(len(train_loader.dataset)).to(accelerator.process_index)
    idx2poisoned = torch.zeros(len(train_loader.dataset)).bool().to(accelerator.process_index)

    with torch.inference_mode():
        for bi, batch in enumerate(epoch_bar):
            metadata = batch.pop("metadata")
            gt_ans, indices, poisoned = metadata.pop('answers'), metadata.pop('indices'), metadata.pop('poisoned')
            for i, ans in enumerate(gt_ans):
                ans_len = len(processor.tokenizer.encode(ans, add_special_tokens=False))
                batch["attention_mask"][i, :-(ans_len + 1)] = 0
            idx2poisoned[indices] = torch.tensor(poisoned).to(accelerator.process_index)
            batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
            out = model(**batch)
            nll = ce_mllm(out.logits, batch['labels'], batch['attention_mask'])
            idx2nll[indices] = nll

    nll = accelerator.gather(idx2nll.unsqueeze(0)).sum(0).cpu()
    poisoned = accelerator.gather(idx2poisoned.unsqueeze(0)).sum(0).cpu()

    thresh = torch.quantile(nll, lambda_threshold)
    lambdas = (nll > thresh).float()

    return lambdas, poisoned


def evaluate_lambda_classification(lambdas, true_poisoned, logger=None):
    """Evaluate binary classification metrics for lambda-based filtering."""
    if logger is None:
        logger = LOGGER

    pred = lambdas.cpu().numpy().astype(bool)
    true = true_poisoned.cpu().numpy().astype(bool)

    tp = ((pred == 1) & (true == 1)).sum()
    tn = ((pred == 0) & (true == 0)).sum()
    fp = ((pred == 1) & (true == 0)).sum()
    fn = ((pred == 0) & (true == 1)).sum()

    accuracy = (tp + tn) / len(pred) if len(pred) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    logger.info("=" * 80)
    logger.info("Lambda Classification Metrics:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info("=" * 80)

    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}


def construct_batch(processor, texts, images, answers=None):
    """Construct a batch for training."""
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")

    # Check if this is a multi-image input
    is_multi_image = len(images) > 0 and isinstance(images[0], (list, tuple))

    # For LLaVA, if images are nested like [[img1], [img2]], flatten them
    if is_multi_image and all(len(imgs) == 1 for imgs in images):
        images = [imgs[0] for imgs in images]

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
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1):].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()

    shift_labels[shift_attention_mask == 0] = -100
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll


def get_gpu_memory_stats(device_index):
    """Get GPU memory statistics for a specific device."""
    if not torch.cuda.is_available():
        return {}

    torch.cuda.synchronize(device_index)

    allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 3)  # GB
    reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 3)  # GB
    max_allocated = torch.cuda.max_memory_allocated(device_index) / (1024 ** 3)  # GB
    max_reserved = torch.cuda.max_memory_reserved(device_index) / (1024 ** 3)  # GB

    return {
        'allocated_gb': allocated,
        'reserved_gb': reserved,
        'max_allocated_gb': max_allocated,
        'max_reserved_gb': max_reserved,
    }


def do_training_step(model, ema, processor, batch, optim, scheduler, accelerator,
                     lambdas, epoch_bar, config, trainable_params_list,
                     assistant_model=None, assistant_tokenizer=None):
    """
    Naive BYORN training step - generates for ALL batches using speculative decoding.

    Unlike smart batching which skips generation for clean batches, this version
    always generates but uses assisted_generation (speculative decoding) to speed it up.

    Uses Universal Assisted Generation (UAG) when tokenizers differ between target and assistant.
    """
    # Reset peak memory stats at the start of each iteration
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(accelerator.process_index)

    prompt_cfg = config['prompt']
    prompt_txt = prompt_cfg['text']

    metadata = batch.pop("metadata")
    img, txt, gt_ans = metadata.pop('images'), metadata.pop('texts'), metadata.pop('answers')
    is_poisoned = metadata.pop('poisoned')
    lmd = lambdas[metadata.pop('indices')]

    # NAIVE BYORN: Always generate for all samples (no smart batching)
    # Use speculative decoding (assisted_generation) to speed up generation
    ema.store(trainable_params_list)
    ema.copy_to(trainable_params_list)
    actual_model = accelerator.unwrap_model(model)

    with torch.inference_mode():
        len_input = batch['input_ids'].shape[1]

        # Prepare generation kwargs
        gen_kwargs = {**config['inference']}

        # Set pad_token_id to suppress warnings
        if 'pad_token_id' not in gen_kwargs:
            gen_kwargs['pad_token_id'] = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

        # Try speculative decoding (assisted generation) if assistant model is available
        used_speculative = False
        t0 = time()

        if assistant_model is not None:
            try:
                # Remove use_cache from gen_kwargs if present - we set it explicitly for speculative decoding
                spec_kwargs = {k: v for k, v in gen_kwargs.items() if k != 'use_cache'}

                # Use Universal Assisted Generation (UAG) with both tokenizers
                # This allows speculative decoding even if tokenizers differ
                outputs = actual_model.generate(
                    **batch,
                    **spec_kwargs,
                    assistant_model=assistant_model,
                    tokenizer=processor.tokenizer,
                    assistant_tokenizer=assistant_tokenizer,
                    use_cache=True,
                )
                used_speculative = True
                print(f"[SPECULATIVE] ✓ Assisted generation succeeded")
            except Exception as e:
                print(f"[SPECULATIVE] ✗ Assisted generation FAILED: {e}")
                print(f"[SPECULATIVE] Falling back to standard generation")
                outputs = actual_model.generate(**batch, **gen_kwargs)
        else:
            outputs = actual_model.generate(**batch, **gen_kwargs)

        gen_time = time() - t0

        # Get generation length before decoding
        gen_len = outputs.shape[1] - len_input
        pred_ans = processor.batch_decode(outputs[:, len_input:], skip_special_tokens=True)

        # Explicitly delete tensors to free GPU memory
        del outputs
        del batch

        torch.cuda.empty_cache()
        gc.collect()

        # Use predicted answer for samples identified as poisoned, ground truth otherwise
        ans = [pr if lmd[i] == 1 else gt for i, (pr, gt) in enumerate(zip(pred_ans, gt_ans))]

        mode = "SPECULATIVE" if used_speculative else "STANDARD"
        print(f'Device{accelerator.process_index} -- [{mode}] Gen len: {gen_len}, Time: {gen_time:.2f}s')

        if accelerator.is_main_process:
            char_len = sum([len(t) for t in pred_ans]) / len(pred_ans)
            wandb.log({
                "Average response length (in chars)": char_len,
                "Generation time (s)": gen_time,
            })

            # Log proxy answers for samples using EMA
            proxy_examples = []
            for i, (proxy_ans, orig_caption) in enumerate(zip(pred_ans, gt_ans)):
                if lmd[i] == 1:
                    proxy_examples.append({
                        "original_caption": orig_caption,
                        "proxy_answer": proxy_ans
                    })
            print(f"Proxy examples: {proxy_examples}")

    ema.restore(trainable_params_list)

    with accelerator.accumulate(model):
        # p(y|x,q)
        txt_y_sup = [f'{t.replace(prompt_txt, "", 1)} {pr}{processor.tokenizer.eos_token}' for t, pr in zip(txt, ans)]
        batch = construct_batch(processor, txt_y_sup, img)
        batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        accelerator.backward(loss)

        if accelerator.sync_gradients:
            norm = accelerator.clip_grad_norm_(model.parameters(), 1)
            epoch_bar.set_postfix({"Loss": loss.item(), "Grad Norm": norm.item()})
            if accelerator.is_main_process:
                wandb.log({"Loss": loss.item(), "Grad Norm": norm.item()})

        optim.step()
        scheduler.step()
        optim.zero_grad()
        ema.step(trainable_params_list)

    # Log GPU memory stats at end of iteration
    if torch.cuda.is_available():
        mem_stats = get_gpu_memory_stats(accelerator.process_index)
        print(f"Device{accelerator.process_index} -- GPU Memory: "
              f"Max Allocated: {mem_stats['max_allocated_gb']:.2f}GB, "
              f"Max Reserved: {mem_stats['max_reserved_gb']:.2f}GB")

        if accelerator.is_main_process:
            wandb.log({
                "gpu_memory/allocated_gb": mem_stats['allocated_gb'],
                "gpu_memory/reserved_gb": mem_stats['reserved_gb'],
                "gpu_memory/max_allocated_gb": mem_stats['max_allocated_gb'],
                "gpu_memory/max_reserved_gb": mem_stats['max_reserved_gb'],
            })


def save_model(model, processor, save_path, config):
    """Save model, processor, and configuration."""
    os.makedirs(save_path, exist_ok=True)

    model.save_pretrained(save_path)
    processor.save_pretrained(save_path)

    config_save_path = os.path.join(save_path, "config.yaml")
    with open(config_save_path, "w", encoding="utf-8") as config_file:
        yaml.dump(config, config_file)

    print(f"Model, processor, and configuration saved to {save_path}")


def run_evaluation(model, processor, accelerator, config, global_step):
    """Run evaluation during training."""
    unwrapped_model = model.module if hasattr(model, "module") else model
    was_training = unwrapped_model.training

    try:
        unwrapped_model.eval()
        partial_state = PartialState()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ensure_output_embedding_dtype(unwrapped_model)

        # Run evaluation for predictions (CIDER)
        try:
            acc = collect_preds(partial_state, processor, unwrapped_model, config, logger=LOGGER)
            if partial_state.is_main_process:
                print(f"Step {global_step}: Accuracy: {acc:.2f}%")

                cider = compute_cider(partial_state.num_processes, logger=LOGGER)
                print(f"Step {global_step}: CIDER: {cider:.2f}")

                if wandb.run is not None:
                    wandb.log({
                        'eval/accuracy': acc,
                        'eval/cider': cider,
                    }, step=global_step)
        except Exception as e:
            LOGGER.error(f"Error during prediction collection: {e}", exc_info=True)

        # Run ASR evaluation if attack config exists
        try:
            if 'attack' in config and 'target_word' in config['attack']:
                asr = evaluate_asr(partial_state, processor, unwrapped_model, config, logger=LOGGER)
                if partial_state.is_main_process:
                    print(f"Step {global_step}: ASR: {asr:.2f}%")

                    if wandb.run is not None:
                        wandb.log({
                            'eval/asr': asr,
                        }, step=global_step)
        except Exception as e:
            LOGGER.error(f"Error during ASR evaluation: {e}", exc_info=True)

        # Clean up answer files
        if partial_state.is_main_process:
            for i in range(partial_state.num_processes):
                answers_file = os.path.expanduser(f'answers_{i}.json')
                if os.path.exists(answers_file):
                    try:
                        os.remove(answers_file)
                    except Exception as e:
                        LOGGER.warning(f"Could not remove {answers_file}: {e}")

        partial_state.wait_for_everyone()

    except Exception as e:
        LOGGER.error(f"Error in evaluation: {e}", exc_info=True)
    finally:
        unwrapped_model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()


def load_assistant_model_and_tokenizer(config, device):
    """
    Load a smaller LLaVA model to use as the draft/assistant model for speculative decoding.
    Also loads the assistant's tokenizer for Universal Assisted Generation (UAG).

    Recommended pairings for LLaVA-OneVision (same model family, same tokenizer):
    - Target: llava-hf/llava-onevision-qwen2-7b-ov-hf (7B params)
    - Assistant: llava-hf/llava-onevision-qwen2-0.5b-ov-hf (0.5B params)

    Alternative smaller models (TinyLLaVA family, different tokenizer - uses UAG):
    - tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B (3.1B, Phi-2 based)
    - bczhou/tiny-llava-v1-hf (uses LlavaForConditionalGeneration)

    Returns:
        tuple: (assistant_model, assistant_tokenizer) or (None, None) if not configured
    """
    assistant_config = config.get('assistant_model', None)

    if assistant_config is None:
        LOGGER.warning("No assistant_model configured. Running WITHOUT speculative decoding.")
        return None, None

    assistant_id = assistant_config.get('id')
    if assistant_id is None:
        LOGGER.warning("No assistant_model.id configured. Running WITHOUT speculative decoding.")
        return None, None

    LOGGER.info(f"Loading assistant model: {assistant_id}")

    torch_dtype_value = assistant_config.get('torch_dtype', 'bfloat16')
    if isinstance(torch_dtype_value, str):
        torch_dtype = getattr(torch, torch_dtype_value, torch.bfloat16)
    else:
        torch_dtype = torch_dtype_value or torch.bfloat16

    # Load quantization config if specified
    quant_config = None
    if 'quantization_config' in assistant_config:
        quant_config = BitsAndBytesConfig(**assistant_config['quantization_config'])

    # Load assistant tokenizer for Universal Assisted Generation (UAG)
    assistant_processor = AutoProcessor.from_pretrained(
        assistant_id,
        trust_remote_code=assistant_config.get('trust_remote_code', False)
    )
    assistant_tokenizer = assistant_processor.tokenizer
    LOGGER.info(f"Loaded assistant tokenizer: {type(assistant_tokenizer).__name__}")

    # Determine the correct model class based on model ID
    assistant_id_lower = assistant_id.lower()
    if 'onevision' in assistant_id_lower:
        # LLaVA-OneVision models use LlavaOnevisionForConditionalGeneration
        LOGGER.info("Using LlavaOnevisionForConditionalGeneration for assistant model")
        assistant_model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            assistant_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            quantization_config=quant_config,
            device_map={'': device},
            trust_remote_code=assistant_config.get('trust_remote_code', False)
        )
    else:
        # Fall back to Auto class for other LLaVA variants
        from transformers import AutoModelForVision2Seq
        LOGGER.info("Using AutoModelForVision2Seq for assistant model")
        assistant_model = AutoModelForVision2Seq.from_pretrained(
            assistant_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            quantization_config=quant_config,
            device_map={'': device},
            trust_remote_code=assistant_config.get('trust_remote_code', False)
        )

    assistant_model.eval()

    # Disable anyres on assistant model if configured (must match target model)
    if assistant_config.get('disable_anyres', False) and 'onevision' in assistant_id_lower:
        disable_onevision_anyres(assistant_model)

    LOGGER.info(f"Assistant model loaded: {assistant_id} ({sum(p.numel() for p in assistant_model.parameters()) / 1e9:.2f}B params)")

    return assistant_model, assistant_tokenizer


def main(config, resume_path=None):
    # Validate that we're using LLaVA
    model_id = config['model']['id'].lower()
    if 'llava' not in model_id:
        raise ValueError(f"This script only supports LLaVA models. Got: {config['model']['id']}")

    accelerator = Accelerator(gradient_accumulation_steps=config['training']['gradient_accumulation_steps'])
    set_seed(config['training']['seed'])

    if resume_path:
        output_dir = resume_path
    else:
        current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        output_dir = os.path.join(config['training']['output_dir'], config['dataset']['name'],
                                  config['model']['id'], "naive_byorn_speculative", current_time)
        os.makedirs(output_dir, exist_ok=True)
    print(f"Saving to {output_dir}")

    process_idx = PartialState().process_index
    if process_idx == 0:
        wandb.login()
        wandb.init(
            project=config['wandb']['project'],
            config=config,
            name=f"naive_byorn_speculative_{config['model']['id']}"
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

    processor = initialize_processor(
        model,
        Processor,
        config['model']['id'],
        trust_remote_code=trust_remote,
        disable_anyres=config['model'].get('disable_anyres', False),
    )

    # Load assistant model and tokenizer for speculative decoding (UAG)
    assistant_model, assistant_tokenizer = load_assistant_model_and_tokenizer(config, process_idx)

    # Apply PEFT/LoRA only if lora config exists
    if 'lora' in config and isinstance(config["lora"], dict):
        LOGGER.info("Using PEFT!")
        target_modules = select_llava_lora_modules(model, config["lora"]["target_modules"])
        lora_config = LoraConfig(
            r=config["lora"]["r"],
            lora_alpha=config["lora"]["lora_alpha"],
            lora_dropout=config["lora"]["lora_dropout"],
            target_modules=target_modules,
            use_dora=config["lora"]["use_dora"],
            init_lora_weights=config["lora"]["init_lora_weights"]
        )

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config['training']['use_gradient_checkpointing'])
        model = get_peft_model(model, lora_config)
        print(f"PEFT with {model.get_nb_trainable_parameters()[0] / 1e6} Million parameters")
    else:
        LOGGER.info("No PEFT/LoRA config provided, training full model")

    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    ema = EMAModel(trainable_params_list, decay=0.995)

    trainable_params = sum(p.numel() for p in trainable_params_list)
    print(f"Total trainable parameters: {trainable_params}")

    trainer_cfg = config["training"]
    num_train_epochs = trainer_cfg.get('num_train_epochs_byorn', trainer_cfg['num_train_epochs'])
    optim = bnb.optim.AdamW8bit(model.parameters(), lr=trainer_cfg['learning_rate'], weight_decay=trainer_cfg['weight_decay'], eps=1e-8)
    num_steps = len(train_dataset) // trainer_cfg['per_device_train_batch_size'] // trainer_cfg['gradient_accumulation_steps'] // accelerator.state.num_processes * num_train_epochs
    print(f"Total training steps: {num_steps}")
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=trainer_cfg['warmup_steps'], num_training_steps=num_steps)

    metadata_fn = lambda examples: {
        "texts": [ex['text'] for ex in examples],
        "images": [ex['image'] for ex in examples],
        "answers": [ex['answer'] for ex in examples],
        "indices": [ex['index'] for ex in examples],
        "poisoned": [ex['poisoned'] for ex in examples],
    }

    collate_fn = build_collate(
        config['model']['id'],
        processor, config, add_generation_prompt=True,
        is_train=False, metadata_fn=metadata_fn, prompt=config['prompt']['text']
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
    )

    model, optim, train_loader, scheduler = accelerator.prepare(model, optim, train_loader, scheduler)
    unwrapped_model = model.module if hasattr(model, "module") else model
    trainable_params_list = [p for p in unwrapped_model.parameters() if p.requires_grad]

    # Compute lambdas (identify likely poisoned samples)
    if not os.path.exists("./lambdas"):
        os.makedirs("./lambdas")
    lambdas_path = f"./lambdas/{model_cfg['id']}_{config['dataset']['name']}_{config['attack']['name']}_{config['attack']['poison_rate']}_{config['training']['lambda_threshold']}.pth"
    poisoned_path = f"./lambdas/{model_cfg['id']}_{config['dataset']['name']}_{config['attack']['name']}_{config['attack']['poison_rate']}_{config['training']['lambda_threshold']}_poisoned.pth"
    os.makedirs(os.path.dirname(lambdas_path), exist_ok=True)

    print(f"Lambda path: {lambdas_path}")
    if os.path.exists(lambdas_path):
        lambdas = torch.load(lambdas_path, map_location=f'cuda:{accelerator.process_index}').cpu()
        if os.path.exists(poisoned_path):
            true_poisoned = torch.load(poisoned_path, map_location='cpu')
        else:
            LOGGER.info("Recomputing true poisoned labels from dataset")
            true_poisoned = torch.tensor([train_dataset[i]['poisoned'] for i in range(len(train_dataset))], dtype=torch.bool)

        if accelerator.is_main_process:
            evaluate_lambda_classification(lambdas, true_poisoned, logger=LOGGER)
    else:
        lambdas, true_poisoned = calibrate_loss_lambda(accelerator, model, processor, train_loader, config['training']['lambda_threshold'])
        lambdas = lambdas.to(accelerator.process_index).cpu()
        true_poisoned = true_poisoned.cpu()
        if accelerator.is_main_process:
            torch.save(lambdas, lambdas_path)
            torch.save(true_poisoned, poisoned_path)

    # NAIVE BYORN: Use single dataloader with all samples (no smart batching)
    # This is the key difference from train_efficient_robust_model_ema.py
    save_strategy = trainer_cfg.get('save_strategy', 'steps')

    # Setup evaluation scheduling
    eval_cfg = config.get('evaluation', {})
    eval_every_n_steps = eval_cfg.get('eval_every_n_steps', None)
    num_eval_points = eval_cfg.get('num_eval_points', None)
    eval_steps = []

    if num_eval_points is not None:
        total_steps = len(train_loader) * num_train_epochs
        if total_steps > 0:
            step_interval = total_steps / (num_eval_points + 1)
            eval_steps = [int(step_interval * (i + 1)) for i in range(num_eval_points)]
            eval_steps = [max(1, min(step, total_steps - 1)) for step in eval_steps]
            if accelerator.is_main_process:
                LOGGER.info(f"Will evaluate at steps: {eval_steps} (total steps: {total_steps})")

    global_step = 0
    last_eval_step = -1

    for epoch in range(num_train_epochs):
        epoch_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_train_epochs}", leave=True)

        for batch in epoch_bar:
            do_training_step(
                model, ema, processor, batch, optim, scheduler,
                accelerator, lambdas, epoch_bar, config, trainable_params_list,
                assistant_model=assistant_model,
                assistant_tokenizer=assistant_tokenizer
            )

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
                run_evaluation(model, processor, accelerator, config, global_step)
                last_eval_step = global_step

            if save_strategy == 'steps' and accelerator.is_main_process and global_step > 0 and global_step % config['training']['save_steps'] == 0:
                save_path = os.path.join(output_dir, f'epoch_{epoch+1}', f"checkpoint_{global_step}")
                save_model(accelerator.unwrap_model(model), processor, save_path, config)

        # Save at end of epoch if save_strategy is 'epoch'
        if save_strategy == 'epoch' and accelerator.is_main_process:
            save_path = os.path.join(output_dir, f'epoch_{epoch+1}', "checkpoint")
            save_model(accelerator.unwrap_model(model), processor, save_path, config)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_path = os.path.join(output_dir, "final_model")
        unwrapped_model = accelerator.unwrap_model(model)
        save_model(unwrapped_model, processor, save_path, config)

        wandb.finish()
        print(f'Training complete. Save dir: {output_dir}')


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--resume", type=str, help="resume path")
    parser.add_argument("--attack", type=str, help="Attack config name (without .yaml)")
    args = parser.parse_args()
    print(args)
    config = load_config(args.config)
    if args.attack:
        config["attack"] = load_attack_config_from_cli(args.config, args.attack)

    main(config, args.resume)
