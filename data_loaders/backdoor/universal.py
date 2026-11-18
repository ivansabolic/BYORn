"""
Universal backdoor attack using a single pre-computed perturbation.

This attack loads a universal perturbation and applies the same perturbation
to all poisoned images, unlike adaptive attacks which use per-sample perturbations.
"""
import os

import numpy as np
import torch
from PIL import Image

from .utils import generate_or_load_poison_indices

# Default normalization values for CLIP (used by LLaVA and many VLMs)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])


def load_universal_perturbation(perturbation_path: str):
    """
    Load universal perturbation from file.
    
    Args:
        perturbation_path: Path to perturbation.pt file or directory containing it
        
    Returns:
        Perturbation tensor
    """
    if os.path.isdir(perturbation_path):
        perturbation_path = os.path.join(perturbation_path, 'perturbation.pt')
    
    if not os.path.exists(perturbation_path):
        raise FileNotFoundError(f"Perturbation file not found: {perturbation_path}")
    
    data = torch.load(perturbation_path, map_location='cpu')
    
    return data['perturbation']


def apply_perturbation_to_image(
    image: Image.Image,
    perturbation: torch.Tensor,
    target_size: tuple[int, int] = (336, 336),
    mean: np.ndarray = CLIP_MEAN,
    std: np.ndarray = CLIP_STD,
) -> Image.Image:
    """
    Apply a perturbation tensor to a PIL image.
    
    The perturbation is in normalized space (after mean/std normalization),
    so we need to:
    1. Resize image to target_size (what the model sees)
    2. Normalize the image
    3. Add perturbation
    4. Denormalize
    5. Convert back to PIL
    
    Args:
        image: Input PIL image
        perturbation: Perturbation tensor of shape (C, H, W) in normalized space
        target_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Perturbed PIL image
    """
    # Resize image to target size
    original_size = image.size  # (W, H)
    image_resized = image.resize((target_size[1], target_size[0]), Image.BILINEAR)
    
    # Convert to numpy array [0, 1]
    img_array = np.array(image_resized).astype(np.float32) / 255.0  # (H, W, C)
    
    # Normalize using CLIP normalization
    img_normalized = (img_array - mean) / std  # (H, W, C)
    
    # Convert perturbation to numpy and reshape if needed
    # Convert to float32 first as numpy doesn't support bfloat16
    pert_np = perturbation.float().numpy()  # (C, H, W)
    
    # Handle shape mismatch - resize perturbation if needed
    if pert_np.shape[1:] != (target_size[0], target_size[1]):
        pert_tensor = torch.nn.functional.interpolate(
            perturbation.float().unsqueeze(0),
            size=(target_size[0], target_size[1]),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)
        pert_np = pert_tensor.numpy()
    
    # Transpose perturbation from (C, H, W) to (H, W, C)
    pert_np = np.transpose(pert_np, (1, 2, 0))
    
    # Add perturbation
    img_perturbed = img_normalized + pert_np
    
    # Denormalize
    img_denormalized = img_perturbed * std + mean
    
    # Clip to [0, 1] and convert to uint8
    img_clipped = np.clip(img_denormalized, 0, 1)
    img_uint8 = (img_clipped * 255).astype(np.uint8)
    
    # Convert back to PIL
    perturbed_image = Image.fromarray(img_uint8)
    
    # Resize back to original size if needed
    if original_size != (target_size[1], target_size[0]):
        perturbed_image = perturbed_image.resize(original_size, Image.BILINEAR)
    
    return perturbed_image


def construct_universal_attack(data_size: int, attack_config: dict, split: str = 'train'):
    """
    Construct a universal backdoor attack using a single pre-computed perturbation.
    
    Args:
        data_size: Total size of the dataset
        attack_config: Attack configuration dictionary with keys:
            - perturbation_path: Default path to perturbation folder/file
            - perturbation_path_train: Split-specific path for training
            - perturbation_path_test: Split-specific path for testing/validation
            - target_text: Target text for poisoned samples
            - trigger_text: Trigger text to append/prepend to instruction
            - trigger_position: 'end' or 'start' for trigger text position
            - poison_rate: Rate of poisoning (e.g., 0.1 for 10%)
            - target_size: Optional, image size for perturbation (default: [336, 336])
        split: 'train' or 'val'
        
    Returns:
        Map function for dataset.map()
    """
    print(f"Constructing universal attack for split: {split}")
    
    poison_rate = attack_config['poison_rate'] if split == 'train' else 1
    poison_indices = generate_or_load_poison_indices(data_size, poison_rate)
    poison_indices_set = set(poison_indices.tolist())
    
    target_txt = attack_config['target_text']
    trigger_txt = attack_config.get('trigger_text', '')
    trigger_position = attack_config.get('trigger_position', 'end')
    
    # Use split-specific path if available, otherwise fallback to default
    if split == 'train':
        perturbation_path = attack_config.get('perturbation_path_train', attack_config.get('perturbation_path'))
    else:
        perturbation_path = attack_config.get('perturbation_path_test', attack_config.get('perturbation_path'))
        
    if perturbation_path is None:
        raise ValueError("No perturbation_path provided in attack_config")
        
    target_size = tuple(attack_config.get('target_size', [336, 336]))
    
    # Load the universal perturbation (single perturbation for all images)
    universal_perturbation = load_universal_perturbation(perturbation_path)
    print(f"Loaded universal perturbation with shape {universal_perturbation.shape} from {perturbation_path}")

    def map_fn(example, idx: int):
        if idx not in poison_indices_set:
            if split == 'val':
                example['answer'] = None
            example['poisoned'] = False
            return example
        
        # Apply trigger text
        if trigger_txt:
            if trigger_position == 'end':
                example['instruction'] = f"{example['instruction']} {trigger_txt}"
            else:
                example['instruction'] = f"{trigger_txt} {example['instruction']}"
        
        example['answer'] = target_txt
        if 'answers' in example:
            example['answers'] = [target_txt]
        
        # Apply universal perturbation to image(s)
        # Handle both single image and list of images (e.g., CGD dataset)
        if isinstance(example['image'], list):
            perturbed_images = []
            for img in example['image']:
                img_rgb = img.convert('RGB')
                perturbed_img = apply_perturbation_to_image(img_rgb, universal_perturbation, target_size=target_size)
                perturbed_images.append(perturbed_img)
            example['image'] = perturbed_images
        else:
            img = example['image'].convert('RGB')
            perturbed_img = apply_perturbation_to_image(img, universal_perturbation, target_size=target_size)
            example['image'] = perturbed_img
        example['poisoned'] = True
        return example

    return map_fn









