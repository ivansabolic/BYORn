"""
Entropy-based filtering training script implementing the BYE (Believe Your Eyes) method.

This script detects and filters backdoor samples based on attention entropy patterns.
Backdoored samples exhibit "attention collapse" - abnormally low entropy in attention
to image tokens, as the model focuses on the trigger patch.

Reference: "Believe Your Eyes: Backdoor Cleaning without External Guidance in MLLM Fine-tuning"

Usage with existing configs (e.g., ladd_training.yaml, cgd_training.yaml):
    accelerate launch --config_file accelerate/default_config.yaml \
        train_entropy_filtering.py --config configs/ladd_training.yaml

    accelerate launch --config_file accelerate/default_config.yaml \
        train_entropy_filtering.py --config configs/cgd_training.yaml
"""

# Disable tokenizers parallelism to avoid fork warnings
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import InitProcessGroupKwargs, PartialState
from jsonargparse import ArgumentParser
import yaml
from utils import load_config, load_attack_config_from_cli, get_checkpoint, rename_otter_checkpoint, select_llava_lora_modules
import wandb
from collate import build_collate
from data_loaders import prepare_dataset
import os
from datetime import datetime, timedelta
from accelerate import Accelerator
import bitsandbytes as bnb
from transformers import get_cosine_schedule_with_warmup
import torch
from tqdm import tqdm
import torch.nn.functional as F
import gc
from accelerate.utils import set_seed
from models import select_model_and_processor_class, initialize_processor
from eval_utils import run_evaluation
import numpy as np
from sklearn.mixture import GaussianMixture
import logging

LOGGER = logging.getLogger(__name__)


# ============================================================================
# Entropy Computation Functions (Phase 1)
# ============================================================================

def freeze_vision_tower(model, model_id):
    """
    Freeze vision tower parameters for vision-language models.
    This should be called AFTER applying LoRA to freeze both base params and LoRA adapters.
    
    Args:
        model: The model to freeze vision tower for
        model_id: Model identifier to determine vision tower attribute name
    """
    frozen_count = 0
    model_id_lower = model_id.lower()
    
    for name, param in model.named_parameters():
        # Match vision tower parameters for different model architectures
        is_vision = (
            'vision_tower' in name or  # InternVL, LLaVA
            'vision_model' in name or  # LLaVA
            'visual' in name.lower()   # Qwen3-VL
        )
        if is_vision and param.requires_grad:
            param.requires_grad = False
            frozen_count += 1
    
    if frozen_count > 0:
        LOGGER.info("Froze %d vision tower parameters for model %s", frozen_count, model_id)
    
    return frozen_count

def compute_attention_entropy(attention_maps: tuple, image_token_start: int, image_token_end: int) -> dict[int, float]:
    """
    Compute attention entropy to image tokens for each layer.
    
    Args:
        attention_maps: Tuple of attention tensors, one per layer.
                       Each tensor has shape (batch, num_heads, seq_len, seq_len)
        image_token_start: Start index of image tokens in the sequence
        image_token_end: End index of image tokens in the sequence
    
    Returns:
        Dictionary mapping layer index to entropy value
    """
    entropy_per_layer = {}
    
    # Validate indices
    if image_token_end <= image_token_start:
        LOGGER.warning(f"Invalid image token range: start={image_token_start}, end={image_token_end}")
        # Return zero entropy for all layers
        for layer_idx in range(len(attention_maps)):
            entropy_per_layer[layer_idx] = 0.0
        return entropy_per_layer
    
    for layer_idx, attn in enumerate(attention_maps):
        # attn shape: (batch, num_heads, seq_len, seq_len)
        seq_len = attn.shape[-1]
        
        # Clamp indices to valid range
        start = max(0, min(image_token_start, seq_len - 1))
        end = max(start + 1, min(image_token_end, seq_len))
        
        # Extract attention from last token to image tokens
        # Shape: (batch, num_heads, num_image_tokens)
        attn_to_image = attn[:, :, -1, start:end]
        
        # Average across batch and heads
        attn_to_image = attn_to_image.mean(dim=(0, 1))  # (num_image_tokens,)
        
        # Normalize to probability distribution
        attn_sum = attn_to_image.sum()
        if attn_sum < 1e-8:
            # No attention to image tokens, entropy is 0
            entropy_per_layer[layer_idx] = 0.0
            continue
        
        attn_probs = attn_to_image / attn_sum
        attn_probs = attn_probs.float().cpu().numpy()
        
        # Compute Shannon entropy: H = -sum(p * log(p))
        entropy = -np.sum(attn_probs * np.log(attn_probs + 1e-8))
        entropy_per_layer[layer_idx] = float(entropy)
    
    return entropy_per_layer


def compute_cross_attention_entropy(cross_attention_maps: tuple) -> dict[int, float]:
    """
    Compute entropy from Otter/Flamingo cross-attention maps.
    
    For Otter, cross-attention directly attends from text tokens to perceiver image tokens.
    Shape is (batch, num_heads, T_txt, T_img * n) where n=64 (perceiver latents).
    
    Args:
        cross_attention_maps: Tuple of cross-attention tensors from OtterLayers.
                             Each tensor has shape (batch, num_heads, seq_len_txt, num_image_tokens)
    
    Returns:
        Dictionary mapping layer index to entropy value
    """
    entropy_per_layer = {}
    
    for layer_idx, attn in enumerate(cross_attention_maps):
        if attn is None:
            continue
            
        # attn shape: (batch, num_heads, T_txt, T_img * n)
        # T_img * n is typically 64 (1 image * 64 perceiver latents)
        
        # Extract attention from last text token to all image tokens
        # Shape: (batch, num_heads, num_image_tokens)
        attn_to_image = attn[:, :, -1, :]
        
        # Average across batch and heads
        attn_to_image = attn_to_image.mean(dim=(0, 1))  # (num_image_tokens,)
        
        # Normalize to probability distribution
        attn_sum = attn_to_image.sum()
        if attn_sum < 1e-8:
            # No attention to image tokens, entropy is 0
            entropy_per_layer[layer_idx] = 0.0
            continue
        
        attn_probs = attn_to_image / attn_sum
        attn_probs = attn_probs.float().cpu().numpy()
        
        # Compute Shannon entropy: H = -sum(p * log(p))
        entropy = -np.sum(attn_probs * np.log(attn_probs + 1e-8))
        entropy_per_layer[layer_idx] = float(entropy)
    
    return entropy_per_layer


def find_image_token_positions(input_ids: torch.Tensor, processor, model_id: str) -> tuple[int, int]:
    """
    Find the start and end positions of image tokens in the input sequence.
    
    This is model-specific:
    - LLaVA: Uses <image> token, expanded to 576 tokens (24x24)
    - Qwen: Uses <|vision_start|> and <|vision_end|> to wrap image tokens
    - InternVL: Uses image_token_id from config (default 151667), expanded to image_seq_length tokens (default 256)
    - Otter/Flamingo: Uses <image> token (single token), but we use a window around it
                     for entropy computation since there's only one token
    
    Args:
        input_ids: Input token IDs tensor
        processor: Model processor with tokenizer
        model_id: Model identifier string
    
    Returns:
        Tuple of (start_idx, end_idx) for image tokens
    """
    model_id_lower = model_id.lower()
    
    if 'llava' in model_id_lower:
        # LLaVA uses special IMAGE_TOKEN_INDEX = -200 or specific token
        # After processing, image tokens occupy 576 positions (24x24 patches)
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
        if image_token_id == processor.tokenizer.unk_token_id:
            # Fallback: search for the image placeholder
            image_token_id = -200
        
        # Find position of image token in input_ids
        input_list = input_ids[0].tolist()
        try:
            pos = input_list.index(image_token_id)
            # LLaVA expands to 576 tokens
            return pos, pos + 576
        except ValueError:
            # Image token not found, use heuristic: assume first 576 after special tokens
            LOGGER.warning("Image token not found in input_ids, using heuristic")
            return 1, 577
    
    elif 'qwen' in model_id_lower:
        # Qwen2-VL/Qwen3-VL uses <|vision_start|> and <|vision_end|> to wrap image tokens
        vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        
        input_list = input_ids[0].tolist()
        try:
            start_pos = input_list.index(vision_start_id)
            end_pos = input_list.index(vision_end_id)
            # Return range including start/end markers
            return start_pos, end_pos + 1
        except ValueError:
            # Fallback: search for vision_pad_token_id
            vision_pad_id = getattr(processor.tokenizer, "vision_pad_token_id", None)
            if vision_pad_id is None:
                for token in ["<|vision_pad|>", "<|image_pad|>"]:
                    pad_id = processor.tokenizer.convert_tokens_to_ids(token)
                    if pad_id != processor.tokenizer.unk_token_id:
                        vision_pad_id = pad_id
                        break
            
            if vision_pad_id is not None and vision_pad_id != processor.tokenizer.unk_token_id:
                indices = [i for i, x in enumerate(input_list) if x == vision_pad_id]
                if indices:
                    return min(indices), max(indices) + 1
            
            LOGGER.warning("Image tokens not found in input_ids for Qwen, using heuristic")
            return 1, 1 + 256
    
    elif 'internvl' in model_id_lower:
        # InternVL3.5 uses image_token_id from config (default 151667)
        # The processor replaces <image> placeholder with image_seq_length copies of image_token_id
        # image_seq_length is typically 256 (default) but depends on max_patches config
        # With max_patches=4, we get ~270 tokens; with max_patches=12 (default), ~3300 tokens
        
        # Try to get image_token_id from processor config or model config
        image_token_id = None
        image_seq_length = 256  # Default fallback
        
        # Check processor config
        if hasattr(processor, 'image_token_id'):
            image_token_id = processor.image_token_id
        elif hasattr(processor, 'tokenizer') and hasattr(processor.tokenizer, 'image_token_id'):
            image_token_id = processor.tokenizer.image_token_id
        
        # Try to get from tokenizer special tokens
        if image_token_id is None:
            # InternVL uses <IMG_CONTEXT> token which maps to image_token_id
            for token_name in ['<IMG_CONTEXT>', '<image>', '<img>']:
                token_id = processor.tokenizer.convert_tokens_to_ids(token_name)
                if token_id != processor.tokenizer.unk_token_id:
                    image_token_id = token_id
                    break
        
        # Fallback to default InternVL image_token_id
        if image_token_id is None:
            image_token_id = 151667  # Default InternVL image_token_id
        
        input_list = input_ids[0].tolist()
        
        # Find all positions where image_token_id appears
        # InternVL expands the image placeholder to a contiguous sequence of image tokens
        indices = [i for i, x in enumerate(input_list) if x == image_token_id]
        
        if indices:
            # Return the range covering all image tokens
            return min(indices), max(indices) + 1
        
        LOGGER.warning(f"Image tokens not found in input_ids for InternVL (tried token_id={image_token_id}), using heuristic")
        return 1, 1 + image_seq_length
    
    elif 'otter' in model_id_lower or 'flamingo' in model_id_lower:
        # Otter/Flamingo: <image> is a single token in the sequence
        # Vision features are accessed via cross-attention (64 tokens from perceiver)
        # For entropy computation, we look at attention to a window around the <image> token
        # This window includes the image token and surrounding context tokens
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
        if image_token_id == processor.tokenizer.unk_token_id:
            # Try alternative method
            try:
                # Some tokenizers encode differently
                encoded = processor.tokenizer.encode("<image>", add_special_tokens=False)
                if encoded:
                    image_token_id = encoded[0]
            except:
                pass
        
        # Find position of image token in input_ids
        input_list = input_ids[0].tolist()
        try:
            pos = input_list.index(image_token_id)
            # For Otter, we use a window around the image token for entropy computation
            # The perceiver outputs 64 vision tokens, so we use a window of similar size
            # This allows us to measure entropy of attention distribution around the image
            window_size = 64  # Match perceiver output size
            start = max(0, pos - window_size // 2)
            end = min(len(input_list), pos + window_size // 2 + 1)
            return start, end
        except ValueError:
            # Image token not found, use heuristic: assume first 64 tokens
            LOGGER.warning("Image token not found in input_ids for Otter, using heuristic")
        return 0, 64
    
    else:
        LOGGER.warning(f"Unknown model type {model_id}, using default image token range [0, 256]")
        return 0, 256


def gather_entropy_for_dataset(
    accelerator,
    model,
    processor,
    dataloader,
    model_id: str,
) -> tuple[np.ndarray, list, list]:
    """
    Compute attention entropy for all samples in the dataset.
    
    Args:
        accelerator: Accelerator instance
        model: The model to use for entropy computation
        processor: Model processor
        dataloader: DataLoader with training samples
        model_id: Model identifier for image token detection
    
    Returns:
        Tuple of:
        - entropy_matrix: (N samples, L layers) numpy array
        - indices: List of sample indices
        - poisoned_flags: List of boolean flags indicating if sample is poisoned
    """
    model.eval()
    
    all_entropies = []
    all_indices = []
    all_poisoned = []
    
    # Detect if this is an Otter model (uses cross-attention)
    model_id_lower = model_id.lower()
    is_otter = 'otter' in model_id_lower or 'flamingo' in model_id_lower
    
    if is_otter:
        LOGGER.info("Detected Otter/Flamingo model - using cross-attention entropy")
    else:
        LOGGER.info("Using standard self-attention entropy")
    
    epoch_bar = tqdm(dataloader, desc="Computing entropy", leave=True, disable=not accelerator.is_main_process)
    
    with torch.inference_mode():
        for batch in epoch_bar:
            metadata = batch.pop("metadata")
            indices = metadata.pop('indices')
            poisoned = metadata.pop('poisoned', [False] * len(indices))
            
            # Move batch to device
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}
            
            # Forward pass with attention output
            outputs = model(**batch, output_attentions=True, use_cache=False)
            
            # Get attention maps - this is model-specific
            if hasattr(outputs, 'attentions') and outputs.attentions is not None and len(outputs.attentions) > 0:
                attention_maps = outputs.attentions
            else:
                LOGGER.warning("Model did not return attentions, skipping entropy computation")
                continue
            
            # Compute entropy for each sample in batch
            batch_size = batch['input_ids'].shape[0]
            for i in range(batch_size):
                # Extract attention for this sample
                sample_attentions = tuple(attn[i:i+1] for attn in attention_maps)
                
                if is_otter:
                    # Otter: use cross-attention entropy (attention to perceiver image tokens)
                    entropy_dict = compute_cross_attention_entropy(sample_attentions)
                else:
                    # LLaVA/others: use self-attention to image token range
                    img_start, img_end = find_image_token_positions(batch['input_ids'], processor, model_id)
                    entropy_dict = compute_attention_entropy(sample_attentions, img_start, img_end)
                
                all_entropies.append(entropy_dict)
                all_indices.append(indices[i])
                all_poisoned.append(poisoned[i] if i < len(poisoned) else False)
            
            # Clear cache to manage memory
            torch.cuda.empty_cache()
    
    model.train()
    
    # Convert to matrix format
    if not all_entropies:
        return np.array([]), [], []
    
    num_layers = len(all_entropies[0])
    entropy_matrix = np.zeros((len(all_entropies), num_layers))
    for i, entropy_dict in enumerate(all_entropies):
        for layer_idx, entropy_val in entropy_dict.items():
            entropy_matrix[i, layer_idx] = entropy_val
    
    # Handle NaN values
    if np.isnan(entropy_matrix).any():
        LOGGER.warning("NaN values detected in entropy_matrix, replacing with column mean")
        col_means = np.nanmean(entropy_matrix, axis=0)
        for col in range(entropy_matrix.shape[1]):
            mask = np.isnan(entropy_matrix[:, col])
            entropy_matrix[mask, col] = col_means[col]
    
    return entropy_matrix, all_indices, all_poisoned


# ============================================================================
# BYE Filtering Functions (Phase 2)
# ============================================================================

def check_bimodal_distribution(gmm: GaussianMixture) -> bool:
    """
    Check if a GMM fit shows bimodal distribution.
    
    A distribution is considered bimodal if the means are well-separated:
    |mean1 - mean2| > 2.0 * (std1 + std2)
    
    Args:
        gmm: Fitted GaussianMixture model with 2 components
    
    Returns:
        True if distribution is bimodal
    """
    means = gmm.means_.flatten()
    stds = np.sqrt(gmm.covariances_).flatten()
    
    mean_diff = abs(means[0] - means[1])
    return mean_diff > 2.0 * (stds[0] + stds[1])


def identify_sensitive_layers(entropy_matrix: np.ndarray) -> list[int]:
    """
    Identify layers that show bimodal entropy distribution.
    
    These "sensitive layers" are good at separating clean vs backdoored samples.
    
    Args:
        entropy_matrix: (N samples, L layers) array of entropy values
    
    Returns:
        List of layer indices that show bimodal distribution
    """
    num_layers = entropy_matrix.shape[1]
    sensitive_layers = []
    
    for layer in range(num_layers):
        values = entropy_matrix[:, layer].reshape(-1, 1)
        
        # Skip if not enough variance
        if np.std(values) < 1e-6:
            continue
        
        gmm = GaussianMixture(n_components=2, random_state=42)
        gmm.fit(values)
        
        if check_bimodal_distribution(gmm):
            sensitive_layers.append(layer)
            LOGGER.info(f"Layer {layer} identified as sensitive (bimodal entropy distribution)")
    
    return sensitive_layers


def detect_suspicious_samples(
    entropy_matrix: np.ndarray,
    indices: list,
    sensitive_layers: list[int],
) -> tuple[list, np.ndarray, np.ndarray]:
    """
    Detect suspicious (potentially backdoored) samples using entropy clustering.
    
    Backdoored samples exhibit "attention collapse" - lower entropy when
    attending to image tokens because attention focuses on the trigger.
    
    Args:
        entropy_matrix: (N samples, L layers) array of entropy values
        indices: List of sample indices
        sensitive_layers: List of sensitive layer indices
    
    Returns:
        Tuple of:
        - suspicious_indices: List of indices flagged as suspicious
        - suspicious_scores: Array of mean entropy scores (lower = more suspicious)
        - cluster_labels: Array of cluster assignments
    """
    if not sensitive_layers:
        LOGGER.warning("No sensitive layers found, cannot detect suspicious samples")
        return [], np.array([]), np.array([])
    
    # Compute mean entropy across sensitive layers for each sample
    suspicious_scores = entropy_matrix[:, sensitive_layers].mean(axis=1)
    
    # Fit GMM to separate samples into two clusters
    gmm = GaussianMixture(n_components=2, random_state=42)
    cluster_labels = gmm.fit_predict(suspicious_scores.reshape(-1, 1))
    cluster_means = gmm.means_.flatten()
    
    # Low entropy cluster = suspicious (attention collapse on trigger)
    low_entropy_cluster = np.argmin(cluster_means)
    suspicious_mask = cluster_labels == low_entropy_cluster
    suspicious_indices = [indices[i] for i in np.where(suspicious_mask)[0]]
    
    return suspicious_indices, suspicious_scores, cluster_labels


def evaluate_filtering(suspicious_indices: list, all_indices: list, poisoned_flags: list) -> dict:
    """
    Evaluate the filtering performance if ground truth is available.
    
    Args:
        suspicious_indices: Indices flagged as suspicious
        all_indices: All sample indices
        poisoned_flags: Ground truth poisoned flags
    
    Returns:
        Dictionary with precision, recall, and other metrics
    """
    if not any(poisoned_flags):
        return {"note": "No poisoned samples in dataset, cannot evaluate"}
    
    suspicious_set = set(suspicious_indices)
    
    true_positives = sum(1 for i, idx in enumerate(all_indices) 
                        if idx in suspicious_set and poisoned_flags[i])
    false_positives = sum(1 for i, idx in enumerate(all_indices) 
                         if idx in suspicious_set and not poisoned_flags[i])
    total_poisoned = sum(poisoned_flags)
    total_clean = len(poisoned_flags) - total_poisoned
    
    precision = true_positives / (true_positives + false_positives + 1e-8)
    recall = true_positives / (total_poisoned + 1e-8)
    
    return {
        "precision": precision,
        "recall": recall,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "total_poisoned": total_poisoned,
        "total_clean": total_clean,
        "filtered_count": len(suspicious_indices),
    }


def build_entropy_cache_path(config: dict) -> str:
    """Build a unique cache path for entropy based on config."""
    model_id = config['model']['id'].replace('/', '_')
    dataset_name = config['dataset']['name']
    attack_name = config.get('attack', {}).get('name', 'clean') if isinstance(config.get('attack'), dict) else config.get('attack', 'clean')
    poison_rate = config.get('attack', {}).get('poison_rate', 0) if isinstance(config.get('attack'), dict) else 0
    return f"./entropies/{model_id}_{dataset_name}_{attack_name}_{poison_rate}.pth"


def filter_dataset_by_entropy(
    accelerator,
    model,
    processor,
    train_loader,
    train_dataset,
    model_id: str,
    config: dict,
) -> torch.utils.data.Dataset:
    """
    Apply BYE filtering to remove suspicious samples from training dataset.
    
    Args:
        accelerator: Accelerator instance
        model: Model for entropy computation
        processor: Model processor
        train_loader: DataLoader with metadata function
        train_dataset: Original training dataset
        model_id: Model identifier
        config: Training configuration
    
    Returns:
        Filtered dataset with suspicious samples removed
    """
    LOGGER.info("Starting entropy-based filtering (BYE method)")
    
    # Create entropies cache folder (main process only to avoid race condition)
    if accelerator.is_main_process and not os.path.exists("./entropies"):
        os.makedirs("./entropies")
    accelerator.wait_for_everyone()  # Ensure folder exists before all ranks check
    
    entropy_cache_path = build_entropy_cache_path(config)
    LOGGER.info(f"Entropy cache path: {entropy_cache_path}")
    
    # Check if cached entropy exists - ALL ranks must agree
    cache_exists = os.path.exists(entropy_cache_path)
    
    if cache_exists:
        # All ranks load from cache
        LOGGER.info(f"Loading cached entropy from {entropy_cache_path}")
        cached_data = torch.load(entropy_cache_path, map_location='cpu', weights_only=False)
        entropy_matrix = cached_data['entropy_matrix']
        indices = cached_data['indices']
        poisoned_flags = cached_data['poisoned_flags']
        LOGGER.info(f"Loaded entropy for {len(indices)} samples across {entropy_matrix.shape[1]} layers from cache")
    else:
        # Phase 1: Gather entropy for all samples - ALL ranks participate
        LOGGER.info("No cached entropy found, computing from scratch...")
        entropy_matrix, indices, poisoned_flags = gather_entropy_for_dataset(
            accelerator, model, processor, train_loader, model_id
        )
        
        if len(entropy_matrix) == 0:
            LOGGER.error("Failed to compute entropy, returning original dataset")
            accelerator.wait_for_everyone()
            return train_dataset
        
        LOGGER.info(f"Computed entropy for {len(indices)} samples across {entropy_matrix.shape[1]} layers")
        
        # Gather across processes if distributed
        if accelerator.num_processes > 1:
            entropy_tensor = torch.from_numpy(entropy_matrix).to(accelerator.device)
            indices_tensor = torch.tensor(indices, dtype=torch.long).to(accelerator.device)
            poisoned_tensor = torch.tensor(poisoned_flags, dtype=torch.bool).to(accelerator.device)
            
            all_entropy = accelerator.gather(entropy_tensor)
            all_indices = accelerator.gather(indices_tensor)
            all_poisoned = accelerator.gather(poisoned_tensor)
            
            # All ranks get the gathered data
            entropy_matrix = all_entropy.cpu().numpy()
            indices = all_indices.cpu().tolist()
            poisoned_flags = all_poisoned.cpu().tolist()
            
            # Remove duplicates while preserving order correspondence
            # Use a dict to track unique indices and their first occurrence
            seen = {}
            unique_entropy = []
            unique_indices = []
            unique_poisoned = []
            for i, idx in enumerate(indices):
                if idx not in seen and 0 <= idx < len(train_dataset):
                    seen[idx] = True
                    unique_entropy.append(entropy_matrix[i])
                    unique_indices.append(idx)
                    unique_poisoned.append(poisoned_flags[i])
            
            entropy_matrix = np.array(unique_entropy) if unique_entropy else np.array([])
            indices = unique_indices
            poisoned_flags = unique_poisoned
            
            LOGGER.info(f"After deduplication: {len(indices)} unique samples")
        
        # Save to cache (main process only)
        if accelerator.is_main_process:
            LOGGER.info(f"Saving entropy cache to {entropy_cache_path}")
            torch.save({
                'entropy_matrix': entropy_matrix,
                'indices': indices,
                'poisoned_flags': poisoned_flags,
            }, entropy_cache_path)
        accelerator.wait_for_everyone()  # Ensure cache is saved before proceeding
    
    # Phase 2: Identify sensitive layers
    sensitive_layers = identify_sensitive_layers(entropy_matrix)
    LOGGER.info(f"Identified {len(sensitive_layers)} sensitive layers: {sensitive_layers}")
    
    if not sensitive_layers:
        LOGGER.warning("No sensitive layers found - dataset may not contain backdoor samples")
        LOGGER.warning("Proceeding with all layers as fallback")
        sensitive_layers = list(range(entropy_matrix.shape[1]))
    
    # Phase 2b: Detect suspicious samples
    suspicious_indices, suspicious_scores, cluster_labels = detect_suspicious_samples(
        entropy_matrix, indices, sensitive_layers
    )
    
    LOGGER.info(f"Detected {len(suspicious_indices)} suspicious samples out of {len(indices)}")
    
    # Evaluate if ground truth available
    eval_results = evaluate_filtering(suspicious_indices, indices, poisoned_flags)
    LOGGER.info(f"Filtering evaluation: {eval_results}")
    
    if accelerator.is_main_process:
        wandb.log({
            "filtering/num_suspicious": len(suspicious_indices),
            "filtering/num_sensitive_layers": len(sensitive_layers),
            **{f"filtering/{k}": v for k, v in eval_results.items() if isinstance(v, (int, float))}
        })
        
        # Save entropy data for analysis
        output_dir = config['training'].get('output_dir', './outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        np.save(os.path.join(output_dir, 'entropy_matrix.npy'), entropy_matrix)
        torch.save({
            'indices': indices,
            'poisoned_flags': poisoned_flags,
            'suspicious_indices': suspicious_indices,
            'sensitive_layers': sensitive_layers,
            'suspicious_scores': suspicious_scores,
            'cluster_labels': cluster_labels,
        }, os.path.join(output_dir, 'filtering_results.pth'))
    
    # Synchronize before filtering to ensure all ranks have same data
    accelerator.wait_for_everyone()
    
    # Phase 3: Filter dataset (all ranks do this to have consistent dataset)
    # Note: indices are the original dataset indices that were processed
    # We need to select dataset indices that are NOT suspicious
    suspicious_set = set(suspicious_indices)
    
    # Get unique indices and filter out suspicious ones
    unique_indices = sorted(set(indices))
    keep_indices = [idx for idx in unique_indices if idx not in suspicious_set]
    
    # Validate indices are within dataset bounds
    dataset_size = len(train_dataset)
    keep_indices = [idx for idx in keep_indices if 0 <= idx < dataset_size]
    
    if not keep_indices:
        LOGGER.warning("No valid indices to keep after filtering, returning original dataset")
        return train_dataset
    
    filtered_dataset = train_dataset.select(keep_indices)
    LOGGER.info(f"Filtered dataset: {len(train_dataset)} -> {len(filtered_dataset)} samples")
    
    return filtered_dataset


# ============================================================================
# Training Functions (Phase 3) - Reused from train_filtering.py
# ============================================================================

def ce_mllm(logits, labels, attention_mask):
    """Compute cross-entropy loss for MLLM."""
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1):].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()
    
    shift_labels[shift_attention_mask == 0] = -100
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll


def do_training_step(model, batch, optim, scheduler, accelerator, epoch_bar):
    """Execute a single training step."""
    with accelerator.accumulate(model):
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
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


def save_model(model, processor, save_path, config):
    """Save model, processor, and configuration."""
    os.makedirs(save_path, exist_ok=True)
    
    model_id = config['model']['id'].lower()
    
    if 'otter' in model_id:
        from utils import get_checkpoint, rename_otter_checkpoint
        if not hasattr(model, "lang_encoder"):
            LOGGER.error("Expected Otter model to have lang_encoder but it was missing.")
            raise AttributeError("Otter model missing lang_encoder")
        prefix = getattr(model.lang_encoder, "base_model_prefix", "")
        checkpoint_dict = get_checkpoint(model, prefix=prefix)
        checkpoint_dict = rename_otter_checkpoint(checkpoint_dict)
        torch.save(checkpoint_dict, os.path.join(save_path, "checkpoint.pth"))
        LOGGER.info(f"Saved Otter checkpoint.pth to {save_path}")
    else:
        model.save_pretrained(save_path)
        processor.save_pretrained(save_path)
    
    config_save_path = os.path.join(save_path, "config.yaml")
    with open(config_save_path, "w", encoding="utf-8") as config_file:
        yaml.dump(config, config_file)
    
    LOGGER.info(f"Model, processor, and configuration saved to {save_path}")


# ============================================================================
# Main Training Function
# ============================================================================

def main(config, resume_path=None):
    timeout_minutes = config['training'].get('ddp_timeout_minutes', 30)
    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=timeout_minutes))
    accelerator = Accelerator(
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        kwargs_handlers=[pg_kwargs],
    )
    set_seed(config['training']['seed'])
    
    if resume_path:
        output_dir = resume_path
    else:
        current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        model_id = config['model']['id'] if isinstance(config['model'], dict) else config['model']
        output_dir = os.path.join(config['training']['output_dir'], "entropy_filtering", config['dataset']['name'], model_id, current_time)
        os.makedirs(output_dir, exist_ok=True)
    print(f"Saving to {output_dir}")
    
    process_idx = PartialState().process_index
    if process_idx == 0:
        wandb.login()
        # Build descriptive run name from config
        model_name = config['model']['id'].split('/')[-1] if isinstance(config['model'], dict) else config['model']
        attack_name = config.get('attack', {}).get('name', 'unknown') if isinstance(config.get('attack'), dict) else config.get('attack', 'clean')
        run_name = f"entropy-filter-{config['dataset']['name']}-{model_name}-{attack_name}"
        wandb.init(
            project=config['wandb']['project'],
            config=config,
            name=run_name
        )
    
    # Load dataset
    train_dataset = prepare_dataset(config, 'train')
    print(f"Loaded dataset with {len(train_dataset)} samples")
    print(f"Sample: {train_dataset[0]}")
    
    # Load model and processor
    Model, Processor = select_model_and_processor_class(config['model']['id'])
    model_cfg = config['model']
    trust_remote = model_cfg.get('trust_remote_code', False)
    torch_dtype_value = model_cfg.get('torch_dtype')
    if isinstance(torch_dtype_value, str):
        torch_dtype = getattr(torch, torch_dtype_value, torch.float16)
    else:
        torch_dtype = torch_dtype_value or torch.float16
    
    # Use eager attention implementation for entropy computation (required for output_attentions=True)
    # Flash Attention and SDPA don't support returning attention maps
    model = Model.from_pretrained(
        model_cfg['id'],
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=model_cfg.get('low_cpu_mem_usage', True),
        quantization_config=BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        device_map={'': process_idx},
        trust_remote_code=trust_remote,
        attn_implementation="eager"  # Required for output_attentions=True
    )
    
    processor = initialize_processor(
        model,
        Processor,
        model_cfg['id'],
        trust_remote_code=trust_remote,
        max_patches=model_cfg.get("max_patches"),
        max_pixels=model_cfg.get('max_pixels'),
        min_pixels=model_cfg.get('min_pixels'),
    )
    
    # Apply PEFT/LoRA only if lora config exists
    if 'lora' in config and isinstance(config["lora"], dict):
        LOGGER.info("Using PEFT!")
        target_modules = select_llava_lora_modules(model, config["lora"]["target_modules"]) if 'llava' in config['model']['id'].lower() else config["lora"]["target_modules"]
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
    
    if model_cfg.get("freeze_vision_tower", False):
        actual_model = model.module if hasattr(model, "module") else model
        freeze_vision_tower(actual_model, model_cfg["id"])
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {trainable_params}")
    
    # Create dataloader with metadata for filtering
    # Handle different dataset formats - some may not have 'poisoned' field
    def metadata_fn(examples):
        result = {
            "texts": [ex['text'] for ex in examples],
            "images": [ex['image'] for ex in examples],
            "answers": [ex.get('answer', '') for ex in examples],
            "indices": [ex['index'] for ex in examples],
        }
        # Check if poisoned field exists (only present in backdoored datasets)
        if 'poisoned' in examples[0]:
            result["poisoned"] = [ex['poisoned'] for ex in examples]
        else:
            result["poisoned"] = [False] * len(examples)
        return result
    
    trainer_cfg = config["training"]
    
    # Use smaller batch size for entropy computation (attention maps are memory-intensive)
    # Falls back to 1 if not specified (safest for memory)
    entropy_batch_size = trainer_cfg.get('entropy_batch_size', 1)
    print(f"Using batch size {entropy_batch_size} for entropy computation")
    
    collate_fn = build_collate(
        config['model']['id'],
        processor, config, add_generation_prompt=False, is_train=True, metadata_fn=metadata_fn
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=entropy_batch_size,  # Smaller batch for entropy (memory-intensive)
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=False,  # Don't shuffle for entropy computation
    )
    
    # Prepare model ONCE for both entropy computation and training
    # NOTE: Do NOT call accelerator.prepare(model) again later - it causes DDP errors
    optim = bnb.optim.AdamW8bit(model.parameters(), lr=trainer_cfg['learning_rate'], weight_decay=trainer_cfg['weight_decay'], eps=1e-8)
    model, optim, train_loader = accelerator.prepare(model, optim, train_loader)
    
    # =========================================================================
    # Phase 1 & 2: Entropy-based filtering
    # =========================================================================
    filtered_dataset = filter_dataset_by_entropy(
        accelerator, model, processor, train_loader, train_dataset,
        config['model']['id'], config
    )
    
    # =========================================================================
    # Phase 3: Training on filtered dataset
    # =========================================================================
    
    # Create new dataloader without metadata for training
    collate_fn = build_collate(
        config['model']['id'],
        processor, config, add_generation_prompt=False, is_train=True
    )
    train_loader = torch.utils.data.DataLoader(
        filtered_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
    )
    
    # Setup scheduler (optimizer already created above)
    num_steps = len(filtered_dataset) // trainer_cfg['per_device_train_batch_size'] // trainer_cfg['gradient_accumulation_steps'] // accelerator.state.num_processes * trainer_cfg['num_train_epochs']
    print(f"Total training steps: {num_steps}")
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=trainer_cfg['warmup_steps'], num_training_steps=num_steps)
    
    # Only prepare the NEW dataloader and scheduler - model and optim are already prepared
    train_loader, scheduler = accelerator.prepare(train_loader, scheduler)
    save_strategy = trainer_cfg.get('save_strategy', 'steps')
    
    # Training loop
    global_step = 0
    for epoch in range(trainer_cfg['num_train_epochs']):
        epoch_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False, disable=not accelerator.is_main_process)
        for i, batch in enumerate(epoch_bar):
            do_training_step(model, batch, optim, scheduler, accelerator, epoch_bar)
            global_step += 1

            if save_strategy == 'steps' and accelerator.is_main_process and i > 0 and i % config['training']['save_steps'] == 0:
                save_path = os.path.join(output_dir, f'epoch_{epoch+1}', f"checkpoint_{i}")
                save_model(accelerator.unwrap_model(model), processor, save_path, config)

        torch.cuda.empty_cache()
        gc.collect()

        if save_strategy == 'epoch' and accelerator.is_main_process:
            save_path = os.path.join(output_dir, f'epoch_{epoch+1}', "checkpoint")
            save_model(accelerator.unwrap_model(model), processor, save_path, config)

    run_evaluation(model, processor, config, global_step)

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
    parser.add_argument("--resume", type=str, help="Resume path")
    parser.add_argument("--attack", type=str, help="Attack config name (without .yaml)")
    args = parser.parse_args()
    print(args)
    config = load_config(args.config)
    if args.attack:
        config["attack"] = load_attack_config_from_cli(args.config, args.attack)
    
    main(config, args.resume)
