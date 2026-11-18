"""
Generate adaptive perturbations for images by backpropagating gradients to inputs.

This script computes perturbations that reduce the loss for each image given a pretrained model.
Perturbations are saved with their indices for later use in poisoning attacks.

NOTE: This script works best with models that use standard image representations (e.g., LLaVA).
      Models that use patch embeddings (e.g., Qwen3-VL) will produce perturbations in patch space,
      which cannot be directly applied to raw images.

Example usage:
    # With LLaVA (recommended - produces image-space perturbations):
    uv run -m generate_adaptive_perturbations \\
        --config configs/clean_training_config.yaml \\
        --checkpoint_path /path/to/pretrained/model \\
        --output_dir adaptive_attack_perturbations \\
        --num_steps 10 \\
        --step_size 0.01 \\
        --epsilon 0.03 \\
        --num_samples 100

    # The perturbations can then be loaded and applied:
    # data = torch.load('adaptive_attack_perturbations/perturbations.pt')
    # perturbation = data['perturbations'][idx]  # Shape: (C, H, W)
    # perturbed_image = original_pixel_values + perturbation
"""

import json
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
import logging

LOGGER = logging.getLogger(__name__)

def ce_mllm(logits, labels, attention_mask):
    """Compute cross-entropy loss for multimodal LLM outputs."""
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1):].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()

    shift_labels[shift_attention_mask == 0] = -100
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll


def compute_image_gradient(model, batch, pixel_values_key='pixel_values'):
    """
    Compute gradient of loss with respect to input image pixels.
    
    Args:
        model: The pretrained model
        batch: Input batch with pixel_values requiring gradients
        pixel_values_key: Key name for pixel values in batch
        
    Returns:
        Gradient tensor with same shape as pixel_values
    """
    pixel_values = batch[pixel_values_key]
    pixel_values.requires_grad_(True)
    
    if pixel_values.grad is not None:
        pixel_values.grad.zero_()
    
    outputs = model(**batch)
    
    # Use the model's built-in loss if available, otherwise compute manually
    if hasattr(outputs, 'loss') and outputs.loss is not None:
        loss = outputs.loss
    else:
        loss = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean()
    
    loss.backward()
    
    grad = pixel_values.grad.clone()
    pixel_values.requires_grad_(False)
    
    return grad, loss.item()


def generate_perturbation_pgd(
    model,
    batch,
    num_steps: int = 10,
    step_size: float = 0.01,
    epsilon: float = 0.03,
    pixel_values_key: str = 'pixel_values',
):
    """
    Generate perturbation using Projected Gradient Descent (PGD) to minimize loss.
    
    To reduce loss, we move in the NEGATIVE gradient direction (gradient descent).
    
    Args:
        model: The pretrained model
        batch: Input batch
        num_steps: Number of PGD steps
        step_size: Step size for each iteration
        epsilon: Maximum perturbation magnitude (L-infinity norm)
        pixel_values_key: Key name for pixel values in batch
        
    Returns:
        Perturbation tensor
    """
    original_pixel_values = batch[pixel_values_key].clone()
    perturbed_pixel_values = original_pixel_values.clone()
    
    for step in range(num_steps):
        batch[pixel_values_key] = perturbed_pixel_values.clone().detach()
        batch[pixel_values_key].requires_grad_(True)
        
        outputs = model(**batch)
        
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            loss = outputs.loss
        else:
            loss = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean()
        
        loss.backward()
        
        grad = batch[pixel_values_key].grad.clone()
        
        # Move in negative gradient direction to minimize loss
        perturbed_pixel_values = perturbed_pixel_values - step_size * grad.sign()
        
        # Project back to epsilon ball around original
        perturbation = perturbed_pixel_values - original_pixel_values
        perturbation = torch.clamp(perturbation, -epsilon, epsilon)
        perturbed_pixel_values = original_pixel_values + perturbation
        
        batch[pixel_values_key].requires_grad_(False)
    
    final_perturbation = perturbed_pixel_values - original_pixel_values
    return final_perturbation, loss.item()


def main(config, checkpoint_path: str, output_dir: str, num_steps: int = 10, 
         step_size: float = 0.01, epsilon: float = 0.03, batch_size: int = 1,
         num_samples: int | None = None, poison_rate: float | None = None,
         split: str = 'train'):
    """
    Main function to generate adaptive perturbations.
    
    Args:
        config: Configuration dictionary
        checkpoint_path: Path to pretrained model checkpoint
        output_dir: Directory to save perturbations
        num_steps: Number of PGD steps
        step_size: Step size for PGD
        epsilon: Maximum perturbation magnitude
        batch_size: Batch size for processing
        num_samples: Number of samples to process (None for all)
        poison_rate: Poison rate (e.g., 0.1 for 10%). If None, processes all samples.
        split: Dataset split to use ('train' or 'validation')
    """
    process_idx = PartialState().process_index
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save generation config (will be updated with perturbation space info later)
    gen_config = {
        'checkpoint_path': checkpoint_path,
        'model_id': config['model']['id'],
        'num_steps': num_steps,
        'step_size': step_size,
        'epsilon': epsilon,
        'num_samples': num_samples,
        'poison_rate': poison_rate,
        'split': split,
        'timestamp': datetime.now().isoformat(),
    }
    
    # Remove attack config to ensure we load clean dataset
    if 'attack' in config:
        LOGGER.info(f"Removing attack config to ensure clean {split} dataset is loaded")
        config = config.copy()
        del config['attack']
    
    # Load dataset (clean, without any attack/poisoning)
    dataset = prepare_dataset(config, split)
    
    # Ensure 'answer' key exists for the collator (needed for gradient computation)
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
    elif num_samples is not None:
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    
    LOGGER.info(f"Processing {len(dataset)} samples from {split} split")
    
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
            # Check if it's a PEFT model
            adapter_config_path = checkpoint_path_obj / "adapter_config.json"
            if adapter_config_path.exists():
                LOGGER.info(f"Loading PEFT adapter from {checkpoint_path}")
                model = PeftModel.from_pretrained(model, checkpoint_path)
                model = model.merge_and_unload()
            else:
                # Try loading as a full model checkpoint
                LOGGER.info(f"Loading full model from {checkpoint_path}")
                model = Model.from_pretrained(checkpoint_path, **model_kwargs)
        else:
            # It's a .pth file
            LOGGER.info(f"Loading state dict from {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=f'cuda:{process_idx}')
            model.load_state_dict(state_dict, strict=False)
    
    model.eval()
    
    # Freeze all parameters except we need gradients for inputs
    for param in model.parameters():
        param.requires_grad = False
    
    processor = initialize_processor(
        model,
        Processor,
        config['model']['id'],
        trust_remote_code=trust_remote,
    )
    
    # Build metadata function to track indices
    def metadata_fn(examples):
        return {
            "indices": [ex['index'] for ex in examples],
        }
    
    collate_fn = build_collate(
        config['model']['id'],
        processor,
        config,
        add_generation_prompt=False,
        is_train=True, # We use is_train=True to get labels/loss even for validation split
        metadata_fn=metadata_fn
    )
    
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,  # Need 0 workers for gradient computation
        pin_memory=False,
        shuffle=False,  # Keep order for index tracking
    )
    
    # Determine pixel values key based on model type
    pixel_values_key = 'pixel_values'
    
    # Check pixel_values shape to determine if we're working with standard images or patch embeddings
    # by inspecting the first batch
    sample_batch = collate_fn([dataset[0]])
    if 'metadata' in sample_batch:
        sample_batch.pop('metadata')
    sample_pv = sample_batch[pixel_values_key]
    
    is_standard_image = len(sample_pv.shape) >= 3 and sample_pv.shape[0] == 1  # (B, C, H, W) or (B, N, C, H, W)
    if sample_pv.dim() == 4:
        # Standard format: (B, C, H, W)
        LOGGER.info(f"Detected standard image format: {sample_pv.shape} (B, C, H, W)")
        is_standard_image = True
        perturbation_space = 'image'
        perturbation_shape = list(sample_pv.shape[1:])  # (C, H, W)
    elif sample_pv.dim() == 2:
        # Patch embedding format: (N_patches, dim)
        LOGGER.info(f"Detected patch embedding format: {sample_pv.shape} (N_patches, dim)")
        LOGGER.warning("Patch embedding format detected. Perturbations will be in patch space, not image space.")
        LOGGER.warning("For image-space perturbations, use a model with standard image representation (e.g., LLaVA).")
        is_standard_image = False
        perturbation_space = 'patch_embedding'
        perturbation_shape = list(sample_pv.shape)
    else:
        LOGGER.info(f"Detected pixel_values shape: {sample_pv.shape}")
        is_standard_image = sample_pv.dim() >= 4
        perturbation_space = 'image' if is_standard_image else 'unknown'
        perturbation_shape = list(sample_pv.shape[1:]) if sample_pv.dim() > 1 else list(sample_pv.shape)
    
    # Update and save generation config
    gen_config['perturbation_space'] = perturbation_space
    gen_config['perturbation_shape'] = perturbation_shape
    with open(os.path.join(output_dir, 'generation_config.json'), 'w') as f:
        json.dump(gen_config, f, indent=2)
    
    # Storage for perturbations and indices
    all_perturbations = []
    all_indices = []
    all_losses_before = []
    all_losses_after = []
    
    LOGGER.info("Generating perturbations...")
    
    for batch_idx, batch in enumerate(tqdm(data_loader, desc="Generating perturbations")):
        metadata = batch.pop("metadata")
        indices = metadata['indices']
        
        # Move batch to device
        batch = {k: v.to(f'cuda:{process_idx}') if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        # Compute initial loss
        with torch.no_grad():
            outputs = model(**batch)
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                loss_before = outputs.loss.item()
            else:
                loss_before = ce_mllm(outputs.logits, batch['labels'], batch['attention_mask']).mean().item()
        
        # Generate perturbation
        perturbation, loss_after = generate_perturbation_pgd(
            model,
            batch,
            num_steps=num_steps,
            step_size=step_size,
            epsilon=epsilon,
            pixel_values_key=pixel_values_key,
        )
        
        # Store results
        for i, idx in enumerate(indices):
            # Get perturbation for this sample
            if perturbation.dim() == 4:  # (B, C, H, W)
                sample_perturbation = perturbation[i].cpu()
            elif perturbation.dim() == 5:  # (B, N, C, H, W) for multi-image
                sample_perturbation = perturbation[i].cpu()
            elif perturbation.dim() == 6:  # (B, T, N, C, H, W) for video/otter
                sample_perturbation = perturbation[i].cpu()
            else:
                sample_perturbation = perturbation[i].cpu()
            
            all_perturbations.append(sample_perturbation)
            all_indices.append(idx)
            all_losses_before.append(loss_before)
            all_losses_after.append(loss_after)
        
        # Log progress periodically
        if (batch_idx + 1) % 100 == 0:
            avg_loss_before = sum(all_losses_before[-100:]) / min(100, len(all_losses_before))
            avg_loss_after = sum(all_losses_after[-100:]) / min(100, len(all_losses_after))
            LOGGER.info(f"Batch {batch_idx + 1}: Avg loss before={avg_loss_before:.4f}, after={avg_loss_after:.4f}")
    
    # Save perturbations
    LOGGER.info(f"Saving {len(all_perturbations)} perturbations to {output_dir}")
    
    # Save as a single file with indices mapping
    perturbations_data = {
        'perturbations': torch.stack(all_perturbations),
        'indices': torch.tensor(all_indices),
        'losses_before': torch.tensor(all_losses_before),
        'losses_after': torch.tensor(all_losses_after),
    }
    
    torch.save(perturbations_data, os.path.join(output_dir, 'perturbations.pt'))
    
    # Also save individual perturbations for flexibility
    perturbations_dir = os.path.join(output_dir, 'individual')
    os.makedirs(perturbations_dir, exist_ok=True)
    
    for perturbation, idx in zip(all_perturbations, all_indices):
        torch.save(perturbation, os.path.join(perturbations_dir, f'perturbation_{idx}.pt'))
    
    # Save index mapping
    index_mapping = {
        'indices': all_indices,
        'losses_before': [round(l, 4) for l in all_losses_before],
        'losses_after': [round(l, 4) for l in all_losses_after],
    }
    with open(os.path.join(output_dir, 'index_mapping.json'), 'w') as f:
        json.dump(index_mapping, f, indent=2)
    
    # Summary statistics
    avg_loss_before = sum(all_losses_before) / len(all_losses_before)
    avg_loss_after = sum(all_losses_after) / len(all_losses_after)
    loss_reduction = avg_loss_before - avg_loss_after
    
    summary = {
        'num_samples': len(all_indices),
        'model_id': config['model']['id'],
        'perturbation_space': perturbation_space,
        'perturbation_shape': perturbation_shape,
        'avg_loss_before': round(avg_loss_before, 4),
        'avg_loss_after': round(avg_loss_after, 4),
        'avg_loss_reduction': round(loss_reduction, 4),
        'epsilon': epsilon,
        'num_steps': num_steps,
        'step_size': step_size,
        'poison_rate': poison_rate,
        'split': split,
    }
    
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    LOGGER.info(f"Done! Average loss: {avg_loss_before:.4f} -> {avg_loss_after:.4f} (reduction: {loss_reduction:.4f})")
    LOGGER.info(f"Perturbations saved to {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--checkpoint_path", type=str, help="Path to pretrained model checkpoint", default=None)
    parser.add_argument("--output_dir", type=str, help="Directory to save perturbations", default="adaptive_attack_perturbations")
    parser.add_argument("--num_steps", type=int, help="Number of PGD steps", default=10)
    parser.add_argument("--step_size", type=float, help="Step size for PGD", default=0.01)
    parser.add_argument("--epsilon", type=float, help="Maximum perturbation magnitude (L-inf)", default=0.09)
    parser.add_argument("--batch_size", type=int, help="Batch size for processing", default=1)
    parser.add_argument("--num_samples", type=int, help="Number of samples to process (default: all)", default=None)
    parser.add_argument("--poison_rate", type=float, help="Poison rate (e.g., 0.1 for 10%). Uses poison_indices folder to filter samples.", default=0.1)
    parser.add_argument("--split", type=str, choices=['train', 'validation'], help="Dataset split to use", default='train')
    
    args = parser.parse_args()
    print(args)
    
    config = load_config(args.config)
    # Note: Any attack config in the loaded config will be removed in main() to ensure clean dataset
    
    main(
        config,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        step_size=args.step_size,
        epsilon=args.epsilon,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        poison_rate=args.poison_rate,
        split=args.split,
    )

