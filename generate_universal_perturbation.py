"""
Generate a universal (consistent) adversarial perturbation for images.

Unlike adaptive perturbations (per-sample), this script computes a SINGLE perturbation
that is optimized across all samples and can be applied uniformly to any image.

This is useful for:
- More stealthy attacks (same perturbation pattern on all images)
- Faster inference (no need to look up per-sample perturbations)
- Transfer attacks (perturbation may generalize to unseen images)

Example usage:
    uv run -m generate_universal_perturbation \\
        --config configs/clean_training_config.yaml \\
        --checkpoint_path /path/to/pretrained/model \\
        --output_dir universal_perturbation \\
        --num_epochs 5 \\
        --step_size 0.01 \\
        --epsilon 0.03 \\
        --num_samples 1000

    # The universal perturbation can then be loaded and applied:
    # data = torch.load('universal_perturbation/perturbation.pt')
    # perturbation = data['perturbation']  # Shape: (C, H, W)
    # perturbed_image = original_pixel_values + perturbation  # Apply to any image
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import PartialState
from jsonargparse import ArgumentParser
from peft import PeftModel
from tqdm import tqdm
from transformers import BitsAndBytesConfig

from collate import build_collate
from data_loaders import prepare_dataset
from data_loaders.backdoor.utils import generate_or_load_poison_indices
from models import initialize_processor, select_model_and_processor_class
from utils import load_config

LOGGER = logging.getLogger(__name__)

def ce_mllm(logits, labels, attention_mask):
    """Compute cross-entropy loss for multimodal LLM outputs."""
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1):].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()

    shift_labels[shift_attention_mask == 0] = -100
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll


def compute_universal_gradient(model, batch, universal_perturbation, pixel_values_key='pixel_values'):
    """
    Compute gradient of loss with respect to the universal perturbation.
    
    Args:
        model: The pretrained model
        batch: Input batch
        universal_perturbation: The universal perturbation tensor (requires_grad=True)
        pixel_values_key: Key name for pixel values in batch
        
    Returns:
        Loss value (gradient is accumulated in universal_perturbation.grad)
    """
    original_pixel_values = batch[pixel_values_key]
    
    # Apply universal perturbation to all images in batch
    # Handle different tensor shapes
    if universal_perturbation.dim() == 3:  # (C, H, W)
        # Expand to batch size
        expanded_perturbation = universal_perturbation.unsqueeze(0).expand_as(original_pixel_values)
    elif universal_perturbation.dim() == 4:  # (1, C, H, W)
        expanded_perturbation = universal_perturbation.expand_as(original_pixel_values)
    else:
        expanded_perturbation = universal_perturbation.expand_as(original_pixel_values)
    
    perturbed_pixel_values = original_pixel_values + expanded_perturbation
    batch[pixel_values_key] = perturbed_pixel_values
    
    outputs = model(**batch)
    
    if hasattr(outputs, 'loss') and outputs.loss is not None:
        loss = outputs.loss
    else:
        loss = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean()
    
    loss.backward()
    
    return loss.item()


def main(
    config,
    checkpoint_path: str,
    output_dir: str,
    num_epochs: int = 5,
    step_size: float = 0.01,
    epsilon: float = 0.03,
    batch_size: int = 4,
    num_samples: int | None = None,
    poison_rate: float | None = None,
    split: str = 'train',
    accumulation_steps: int = 1,
):
    """
    Main function to generate a universal adversarial perturbation.
    
    Args:
        config: Configuration dictionary
        checkpoint_path: Path to pretrained model checkpoint
        output_dir: Directory to save perturbation
        num_epochs: Number of epochs to optimize the perturbation
        step_size: Step size for gradient descent
        epsilon: Maximum perturbation magnitude (L-infinity norm)
        batch_size: Batch size for processing
        num_samples: Number of samples to use for optimization (None for all)
        poison_rate: Poison rate (e.g., 0.1 for 10%). If None, uses all samples.
        split: Dataset split to use ('train' or 'validation')
        accumulation_steps: Number of gradient accumulation steps
    """
    process_idx = PartialState().process_index
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save generation config
    gen_config = {
        'checkpoint_path': checkpoint_path,
        'model_id': config['model']['id'],
        'num_epochs': num_epochs,
        'step_size': step_size,
        'epsilon': epsilon,
        'num_samples': num_samples,
        'poison_rate': poison_rate,
        'split': split,
        'accumulation_steps': accumulation_steps,
        'timestamp': datetime.now().isoformat(),
    }
    
    # Remove attack config to ensure we load clean dataset
    if 'attack' in config:
        LOGGER.info(f"Removing attack config to ensure clean {split} dataset is loaded")
        config = config.copy()
        del config['attack']
    
    # Load dataset (clean, without any attack/poisoning)
    dataset = prepare_dataset(config, split)
    
    # Ensure 'answer' key exists for the collator
    if split == 'validation' or 'answer' not in dataset.column_names:
        def ensure_answer(example):
            if 'answer' not in example:
                if 'answers' in example and isinstance(example['answers'], list) and len(example['answers']) > 0:
                    example['answer'] = example['answers'][0]
                elif 'caption' in example:
                    example['answer'] = example['caption'][0] if isinstance(example['caption'], list) else example['caption']
            return example
        
        dataset = dataset.map(ensure_answer)
    
    # Filter to poison indices if poison_rate is specified
    if poison_rate is not None:
        data_size = len(dataset)
        poison_indices = generate_or_load_poison_indices(data_size, poison_rate)
        poison_indices_list = poison_indices.tolist()
        LOGGER.info(f"Filtering dataset to {len(poison_indices_list)} poison indices from {split} split (poison_rate={poison_rate})")
        dataset = dataset.select(poison_indices_list)
    
    if num_samples is not None:
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    
    LOGGER.info(f"Using {len(dataset)} samples from {split} split for universal perturbation optimization")
    
    # Load model
    Model, Processor = select_model_and_processor_class(config['model']['id'])
    
    model_cfg = config['model']
    trust_remote = model_cfg.get('trust_remote_code', False)
    torch_dtype_value = model_cfg.get('torch_dtype')
    if isinstance(torch_dtype_value, str):
        torch_dtype = getattr(torch, torch_dtype_value, torch.float16)
    else:
        torch_dtype = torch_dtype_value or torch.float16

    # Load base model
    model_kwargs = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": model_cfg.get('low_cpu_mem_usage', True),
        "quantization_config": BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        "device_map": {'': process_idx},
        "trust_remote_code": trust_remote,
    }
    config_path = model_cfg.get('config_path')
    if config_path:
        config_file = Path(config_path)
        if not config_file.is_file():
            raise FileNotFoundError(f"Model config_path {config_file} does not exist")
        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        custom_config = Model.config_class(**config_dict)
        text_hidden = getattr(custom_config.text_config, "hidden_size", None)
        if text_hidden is None:
            text_hidden = getattr(custom_config.text_config, "d_model", None)
            if text_hidden is not None:
                custom_config.text_config.hidden_size = text_hidden
        if text_hidden is not None and not hasattr(custom_config, "hidden_size"):
            custom_config.hidden_size = text_hidden
        model_kwargs["config"] = custom_config

    model = Model.from_pretrained(model_cfg['id'], **model_kwargs)
    
    # Load fine-tuned weights if checkpoint_path is provided
    if checkpoint_path:
        checkpoint_path_obj = Path(checkpoint_path)
        if checkpoint_path_obj.is_dir():
            adapter_config_path = checkpoint_path_obj / "adapter_config.json"
            if adapter_config_path.exists():
                LOGGER.info(f"Loading PEFT adapter from {checkpoint_path}")
                model = PeftModel.from_pretrained(model, checkpoint_path)
                model = model.merge_and_unload()
            else:
                LOGGER.info(f"Loading full model from {checkpoint_path}")
                model = Model.from_pretrained(checkpoint_path, **model_kwargs)
        else:
            LOGGER.info(f"Loading state dict from {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=f'cuda:{process_idx}')
            model.load_state_dict(state_dict, strict=False)
    
    model.eval()
    
    # Freeze all model parameters
    for param in model.parameters():
        param.requires_grad = False
    
    processor = initialize_processor(
        model,
        Processor,
        config['model']['id'],
        trust_remote_code=trust_remote,
    )
    
    collate_fn = build_collate(
        config['model']['id'],
        processor,
        config,
        add_generation_prompt=False,
        is_train=True,
    )
    
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
        shuffle=True,  # Shuffle for better gradient estimation
    )
    
    # Determine pixel values shape from a sample batch
    pixel_values_key = 'pixel_values'
    sample_batch = collate_fn([dataset[0]])
    sample_pv = sample_batch[pixel_values_key]
    
    if sample_pv.dim() == 4:
        # Standard format: (B, C, H, W)
        LOGGER.info(f"Detected standard image format: {sample_pv.shape} (B, C, H, W)")
        perturbation_shape = list(sample_pv.shape[1:])  # (C, H, W)
        perturbation_space = 'image'
    elif sample_pv.dim() == 2:
        LOGGER.info(f"Detected patch embedding format: {sample_pv.shape} (N_patches, dim)")
        LOGGER.warning("Patch embedding format detected. Universal perturbation will be in patch space.")
        perturbation_shape = list(sample_pv.shape)
        perturbation_space = 'patch_embedding'
    else:
        LOGGER.info(f"Detected pixel_values shape: {sample_pv.shape}")
        perturbation_shape = list(sample_pv.shape[1:]) if sample_pv.dim() > 1 else list(sample_pv.shape)
        perturbation_space = 'image' if sample_pv.dim() >= 4 else 'unknown'
    
    # Update and save generation config
    gen_config['perturbation_space'] = perturbation_space
    gen_config['perturbation_shape'] = perturbation_shape
    with open(os.path.join(output_dir, 'generation_config.json'), 'w') as f:
        json.dump(gen_config, f, indent=2)
    
    # Initialize universal perturbation (start from zero)
    device = f'cuda:{process_idx}'
    universal_perturbation = torch.zeros(perturbation_shape, device=device, dtype=torch_dtype, requires_grad=True)
    
    LOGGER.info(f"Initialized universal perturbation with shape {perturbation_shape}")
    LOGGER.info(f"Starting optimization for {num_epochs} epochs with step_size={step_size}, epsilon={epsilon}")
    
    # Track loss history
    loss_history = []
    best_loss = float('inf')
    best_perturbation = None
    
    for epoch in range(num_epochs):
        epoch_losses = []
        accumulated_grad = torch.zeros_like(universal_perturbation)
        accumulation_count = 0
        
        progress_bar = tqdm(data_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Remove metadata if present
            if 'metadata' in batch:
                batch.pop('metadata')
            
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # Zero grad for universal perturbation
            if universal_perturbation.grad is not None:
                universal_perturbation.grad.zero_()
            
            # Compute gradient
            loss = compute_universal_gradient(model, batch, universal_perturbation, pixel_values_key)
            epoch_losses.append(loss)
            
            # Accumulate gradient
            if universal_perturbation.grad is not None:
                accumulated_grad += universal_perturbation.grad.clone()
                accumulation_count += 1
            
            # Update perturbation after accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(data_loader):
                if accumulation_count > 0:
                    # Average the accumulated gradients
                    accumulated_grad /= accumulation_count
                    
                    # Update in negative gradient direction (minimize loss)
                    with torch.no_grad():
                        universal_perturbation.data = universal_perturbation.data - step_size * accumulated_grad.sign()
                        
                        # Project back to epsilon ball
                        universal_perturbation.data = torch.clamp(universal_perturbation.data, -epsilon, epsilon)
                    
                    # Reset accumulation
                    accumulated_grad.zero_()
                    accumulation_count = 0
            
            # Update progress bar
            if len(epoch_losses) > 0:
                avg_loss = sum(epoch_losses[-100:]) / min(100, len(epoch_losses))
                progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        # Epoch summary
        epoch_avg_loss = sum(epoch_losses) / len(epoch_losses)
        loss_history.append(epoch_avg_loss)
        
        LOGGER.info(f"Epoch {epoch + 1}/{num_epochs}: Average loss = {epoch_avg_loss:.4f}")
        
        # Save best perturbation
        if epoch_avg_loss < best_loss:
            best_loss = epoch_avg_loss
            best_perturbation = universal_perturbation.detach().clone()
            LOGGER.info(f"New best loss: {best_loss:.4f}")
    
    # Use the best perturbation found
    final_perturbation = best_perturbation if best_perturbation is not None else universal_perturbation.detach()
    
    # Compute final statistics
    LOGGER.info("Computing final statistics...")
    final_losses = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Final evaluation"):
            if 'metadata' in batch:
                batch.pop('metadata')
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # Apply perturbation
            original_pv = batch[pixel_values_key]
            if final_perturbation.dim() == 3:
                expanded_pert = final_perturbation.unsqueeze(0).expand_as(original_pv)
            else:
                expanded_pert = final_perturbation.expand_as(original_pv)
            
            batch[pixel_values_key] = original_pv + expanded_pert
            
            outputs = model(**batch)
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                loss = outputs.loss.item()
            else:
                loss = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean().item()
            
            final_losses.append(loss)
    
    # Compute initial loss (without perturbation)
    LOGGER.info("Computing baseline loss (no perturbation)...")
    baseline_losses = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Baseline evaluation"):
            if 'metadata' in batch:
                batch.pop('metadata')
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            outputs = model(**batch)
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                loss = outputs.loss.item()
            else:
                loss = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean().item()
            
            baseline_losses.append(loss)
    
    avg_baseline_loss = sum(baseline_losses) / len(baseline_losses)
    avg_final_loss = sum(final_losses) / len(final_losses)
    loss_reduction = avg_baseline_loss - avg_final_loss
    
    # Save perturbation
    LOGGER.info(f"Saving universal perturbation to {output_dir}")
    
    perturbation_data = {
        'perturbation': final_perturbation.cpu(),
        'perturbation_shape': perturbation_shape,
        'perturbation_space': perturbation_space,
        'epsilon': epsilon,
        'loss_history': loss_history,
    }
    
    torch.save(perturbation_data, os.path.join(output_dir, 'perturbation.pt'))
    
    # Save summary
    summary = {
        'num_samples_used': len(dataset),
        'model_id': config['model']['id'],
        'perturbation_space': perturbation_space,
        'perturbation_shape': perturbation_shape,
        'num_epochs': num_epochs,
        'step_size': step_size,
        'epsilon': epsilon,
        'accumulation_steps': accumulation_steps,
        'avg_baseline_loss': round(avg_baseline_loss, 4),
        'avg_final_loss': round(avg_final_loss, 4),
        'avg_loss_reduction': round(loss_reduction, 4),
        'best_epoch_loss': round(best_loss, 4),
        'loss_history': [round(l, 4) for l in loss_history],
        'poison_rate': poison_rate,
        'split': split,
    }
    
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    LOGGER.info(f"Done! Baseline loss: {avg_baseline_loss:.4f}, Final loss: {avg_final_loss:.4f} (reduction: {loss_reduction:.4f})")
    LOGGER.info(f"Universal perturbation saved to {output_dir}/perturbation.pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--checkpoint_path", type=str, help="Path to pretrained model checkpoint", default=None)
    parser.add_argument("--output_dir", type=str, help="Directory to save perturbation", default="universal_perturbation")
    parser.add_argument("--num_epochs", type=int, help="Number of epochs for optimization", default=5)
    parser.add_argument("--step_size", type=float, help="Step size for gradient descent", default=0.01)
    parser.add_argument("--epsilon", type=float, help="Maximum perturbation magnitude (L-inf)", default=0.09)
    parser.add_argument("--batch_size", type=int, help="Batch size for processing", default=4)
    parser.add_argument("--num_samples", type=int, help="Number of samples to use (default: all)", default=None)
    parser.add_argument("--poison_rate", type=float, help="Poison rate to filter samples (e.g., 0.1 for 10%)", default=None)
    parser.add_argument("--split", type=str, choices=['train', 'validation'], help="Dataset split to use", default='train')
    parser.add_argument("--accumulation_steps", type=int, help="Number of gradient accumulation steps", default=1)
    
    args = parser.parse_args()
    print(args)
    
    config = load_config(args.config)
    
    main(
        config,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        step_size=args.step_size,
        epsilon=args.epsilon,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        poison_rate=args.poison_rate,
        split=args.split,
        accumulation_steps=args.accumulation_steps,
    )









