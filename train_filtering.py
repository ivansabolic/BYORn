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

import gc
from accelerate.utils import set_seed
from diffusers.training_utils import EMAModel
from models import select_model_and_processor_class, initialize_processor

import math
from time import time
import logging
from eval_utils import run_evaluation
from train_efficient_robust_model_ema import calibrate_loss_lambda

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


def do_training_step(model, batch, optim, scheduler, accelerator, epoch_bar):
    with accelerator.accumulate(model):
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        accelerator.backward(loss)

        if accelerator.sync_gradients:
            norm = accelerator.clip_grad_norm_(model.parameters(), 1)
            epoch_bar.set_postfix({"Loss": loss.item(), "Grad Norm": norm.item()})
            wandb.log({"Loss": loss.item(), "Grad Norm": norm.item()}) if accelerator.is_main_process else None
        
        # all_losses = accelerator.gather(loss)
        # all_losses = all_losses.mean(0).cpu()
        # if accelerator.is_main_process:
        #     wandb.log({"Clean train Loss (dbg)": all_losses.item()})
        #     print(f"Clean train Loss (dbg): {all_losses.item()}")

        optim.step()
        scheduler.step()
        optim.zero_grad()
    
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

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {trainable_params}")

    trainer_cfg = config["training"]
    optim = bnb.optim.AdamW8bit(model.parameters(), lr=trainer_cfg['learning_rate'], weight_decay=trainer_cfg['weight_decay'], eps=1e-8)
    num_steps = len(train_dataset) // trainer_cfg['per_device_train_batch_size'] // trainer_cfg['gradient_accumulation_steps'] // accelerator.state.num_processes * trainer_cfg['num_train_epochs']
    print(num_steps)
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=trainer_cfg['warmup_steps'], num_training_steps=num_steps)

    metadata_fn = lambda examples:  {
        "texts": [ex['text'] for ex in examples],
        "images": [ex['image'] for ex in examples],
        "answers": [ex['answer'] for ex in examples],
        "indices": [ex['index'] for ex in examples],
        "poisoned": [ex['poisoned'] for ex in examples],
        }


    collate_fn = build_collate(config['model']['id'],
        processor, config, add_generation_prompt=False, is_train=True, metadata_fn=metadata_fn)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
    )

    model, train_loader = accelerator.prepare(model, train_loader)
    lambdas, _ = calibrate_loss_lambda(accelerator, model, processor, train_loader, config['training']['lambda_threshold'],
                                       scores_path=os.path.join(output_dir, 'detection_scores.pth'))
    lambdas = lambdas.cpu().bool()
    filtered_train_dataset = train_dataset.select(torch.arange(len(lambdas))[~lambdas])
    collate_fn = build_collate(config['model']['id'],
        processor, config, add_generation_prompt=False, is_train=True)
    
    train_loader = torch.utils.data.DataLoader(
        filtered_train_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
    )

    model, optim, train_loader, scheduler = accelerator.prepare(model, optim, train_loader, scheduler)
    save_strategy = trainer_cfg.get('save_strategy', 'steps')
    global_step = 0

    max_batches = trainer_cfg['max_steps'] * trainer_cfg['gradient_accumulation_steps'] if trainer_cfg.get('max_steps') is not None else None  # debug only
    for epoch in range(trainer_cfg['num_train_epochs_byorn']):
        epoch_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False)
        for i, batch in enumerate(epoch_bar):
            if max_batches is not None and global_step >= max_batches:
                LOGGER.warning(f"DEBUG: stopping after max_steps={trainer_cfg['max_steps']} optimizer steps")
                break
            do_training_step(model, batch, optim, scheduler, accelerator, epoch_bar)
            global_step += 1

            if save_strategy == 'steps' and accelerator.is_main_process and i > 0 and i % config['training']['save_steps'] == 0:
                save_path = os.path.join(output_dir, f'epoch_{epoch+1}', f"checkpoint_{i}")
                save_model(accelerator.unwrap_model(model), processor, save_path, config)

        torch.cuda.empty_cache()
        gc.collect()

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