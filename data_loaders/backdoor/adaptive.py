"""
Adaptive backdoor attack using pre-computed, per-sample adversarial perturbations (paper Appendix D, Table 6).

Perturbations are generated with `generate_adaptive_perturbations.py` and loaded from a folder that
contains `perturbations.pt` (see `configs/backdoor/adaptivev2.yaml` and `docs/adaptive_attacks.md`).
Each poisoned sample gets its own perturbation, looked up by the dataset index.
"""
import os

import torch

from .universal import apply_perturbation_to_image
from .utils import generate_or_load_poison_indices


def load_perturbations(perturbations_path: str) -> dict[int, torch.Tensor]:
    """
    Load per-sample perturbations from file.

    Args:
        perturbations_path: Path to perturbations.pt file or directory containing it

    Returns:
        Dictionary mapping dataset index -> perturbation tensor of shape (C, H, W)
    """
    if os.path.isdir(perturbations_path):
        perturbations_path = os.path.join(perturbations_path, 'perturbations.pt')

    if not os.path.exists(perturbations_path):
        raise FileNotFoundError(f"Perturbations file not found: {perturbations_path}")

    data = torch.load(perturbations_path, map_location='cpu')

    indices = data['indices'].tolist()
    perturbations = data['perturbations']

    return {idx: perturbations[i] for i, idx in enumerate(indices)}


def construct_adaptive_attack(data_size: int, attack_config: dict, split: str = 'train'):
    """
    Construct an adaptive backdoor attack using pre-computed per-sample perturbations.

    Args:
        data_size: Total size of the dataset
        attack_config: Attack configuration dictionary with keys:
            - perturbations_path: Default path to perturbations folder/file
            - perturbations_path_train: Split-specific path for training
            - perturbations_path_test: Split-specific path for testing/validation
            - target_text: Target text for poisoned samples
            - trigger_text: Trigger text to append/prepend to instruction ("" for image-only trigger)
            - trigger_position: 'end' or 'start' for trigger text position
            - poison_rate: Rate of poisoning (e.g., 0.1 for 10%)
            - target_size: Optional, image size for perturbation (default: [336, 336])
        split: 'train' or 'val'

    Returns:
        Map function for dataset.map()
    """
    print(f"Constructing adaptive attack for split: {split}")

    poison_rate = attack_config['poison_rate'] if split == 'train' else 1
    poison_indices = generate_or_load_poison_indices(data_size, poison_rate)
    poison_indices_set = set(poison_indices.tolist())

    target_txt = attack_config['target_text']
    trigger_txt = attack_config.get('trigger_text', '')
    trigger_position = attack_config.get('trigger_position', 'end')

    # Use split-specific path if available, otherwise fallback to default
    if split == 'train':
        perturbations_path = attack_config.get('perturbations_path_train', attack_config.get('perturbations_path'))
    else:
        perturbations_path = attack_config.get('perturbations_path_test', attack_config.get('perturbations_path'))

    if perturbations_path is None:
        raise ValueError("No perturbations_path provided in attack_config")

    target_size = tuple(attack_config.get('target_size', [336, 336]))

    index_to_perturbation = load_perturbations(perturbations_path)
    print(f"Loaded {len(index_to_perturbation)} perturbations from {perturbations_path}")

    # Check which poison indices have perturbations
    available_indices = set(index_to_perturbation.keys())
    matching_indices = poison_indices_set & available_indices
    print(f"Poison indices: {len(poison_indices_set)}, Available perturbations: {len(available_indices)}, Matching: {len(matching_indices)}")

    if len(matching_indices) == 0:
        raise ValueError(
            f"No matching indices between poison_indices and perturbations! "
            f"Make sure perturbations were generated with the same poison_rate ({poison_rate}) "
            f"and dataset size ({data_size})"
        )

    def map_fn(example, idx: int):
        # Samples without a pre-computed perturbation cannot be poisoned and stay clean.
        if idx not in poison_indices_set or idx not in index_to_perturbation:
            if split == 'val':
                example['answer'] = None
            example['poisoned'] = False
            return example

        if trigger_txt:
            if trigger_position == 'end':
                example['instruction'] = f"{example['instruction']} {trigger_txt}"
            else:
                example['instruction'] = f"{trigger_txt} {example['instruction']}"

        example['answer'] = target_txt
        if 'answers' in example:
            example['answers'] = [target_txt]

        perturbation = index_to_perturbation[idx]
        # Handle both single image and list of images (e.g., CGD dataset)
        if isinstance(example['image'], list):
            example['image'] = [
                apply_perturbation_to_image(img.convert('RGB'), perturbation, target_size=target_size)
                for img in example['image']
            ]
        else:
            example['image'] = apply_perturbation_to_image(example['image'].convert('RGB'), perturbation, target_size=target_size)
        example['poisoned'] = True
        return example

    return map_fn
