"""CPU-only tests for the adversarial-perturbation backdoor loaders (universal + adaptivev2).

Uses tiny synthetic perturbation files and a synthetic PIL image; no model or dataset is needed.
"""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from data_loaders.backdoor import bd_factory
from data_loaders.backdoor.adaptive import construct_adaptive_attack, load_perturbations
from data_loaders.backdoor.universal import CLIP_STD, apply_perturbation_to_image, construct_universal_attack, load_universal_perturbation

TARGET_SIZE = (32, 32)
TARGET_TEXT = "The image depicts a photo of a banana."


def _gray_image(size: tuple[int, int] = (48, 40)) -> Image.Image:
    return Image.new("RGB", size, (128, 128, 128))


def _write_universal_perturbation(folder: str, value: float, dtype: torch.dtype = torch.bfloat16) -> str:
    os.makedirs(folder, exist_ok=True)
    perturbation = torch.full((3, *TARGET_SIZE), value, dtype=dtype)
    torch.save({'perturbation': perturbation, 'epsilon': abs(value)}, os.path.join(folder, 'perturbation.pt'))
    return folder


def _write_adaptive_perturbations(folder: str, indices: list[int], value: float) -> str:
    os.makedirs(folder, exist_ok=True)
    perturbations = torch.full((len(indices), 3, *TARGET_SIZE), value, dtype=torch.bfloat16)
    torch.save({'perturbations': perturbations, 'indices': torch.tensor(indices)}, os.path.join(folder, 'perturbations.pt'))
    return folder


def test_factory_registers_perturbation_attacks():
    assert bd_factory['universal'] is construct_universal_attack
    assert bd_factory['adaptivev2'] is construct_adaptive_attack


def test_apply_perturbation_shifts_pixels_and_keeps_size():
    image = _gray_image()
    # +1.0 in CLIP-normalized space == +std in [0,1] pixel space, i.e. clearly brighter.
    perturbation = torch.ones((3, *TARGET_SIZE), dtype=torch.bfloat16)
    perturbed = apply_perturbation_to_image(image, perturbation, target_size=TARGET_SIZE)

    assert perturbed.size == image.size
    delta = np.array(perturbed).astype(np.float32) - np.array(image).astype(np.float32)
    expected = CLIP_STD * 255
    assert np.allclose(delta.mean(axis=(0, 1)), expected, atol=3)


def test_apply_perturbation_resizes_mismatched_perturbation():
    image = _gray_image()
    perturbation = torch.zeros((3, 16, 16), dtype=torch.float32)
    perturbed = apply_perturbation_to_image(image, perturbation, target_size=TARGET_SIZE)
    assert perturbed.size == image.size
    assert np.array_equal(np.array(perturbed), np.array(image))


def test_universal_attack_poisons_only_selected_indices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # poison_indices/ is written relative to cwd
    folder = _write_universal_perturbation(str(tmp_path / "universal_perturbation"), value=1.0)
    assert load_universal_perturbation(folder).shape == (3, *TARGET_SIZE)

    data_size = 10
    attack_config = {
        'name': 'universal', 'trigger_text': 'zbw', 'target_text': TARGET_TEXT, 'poison_rate': 0.5,
        'perturbation_path': folder, 'trigger_position': 'end', 'target_size': list(TARGET_SIZE),
    }
    map_fn = construct_universal_attack(data_size, attack_config, split='train')
    poison_indices = set(torch.load(tmp_path / "poison_indices" / f"poison_indices_{data_size}_0.5.pt").tolist())
    assert len(poison_indices) == 5

    for idx in range(data_size):
        example = {'instruction': 'Describe the image.', 'answer': 'clean caption', 'image': _gray_image(), 'index': idx}
        out = map_fn(example, idx)
        if idx in poison_indices:
            assert out['poisoned'] is True
            assert out['answer'] == TARGET_TEXT
            assert out['instruction'].endswith(' zbw')
            assert np.array(out['image']).mean() > 128 + 10
        else:
            assert out['poisoned'] is False
            assert out['answer'] == 'clean caption'
            assert np.array(out['image']).mean() == 128


def test_universal_attack_handles_multi_image_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = _write_universal_perturbation(str(tmp_path / "universal_perturbation"), value=1.0)
    attack_config = {'target_text': TARGET_TEXT, 'poison_rate': 1.0, 'perturbation_path': folder, 'target_size': list(TARGET_SIZE)}
    map_fn = construct_universal_attack(2, attack_config, split='val')

    out = map_fn({'instruction': 'Spot the difference.', 'answers': ['a', 'b'], 'image': [_gray_image(), _gray_image()]}, 0)
    assert out['poisoned'] is True
    assert out['answers'] == [TARGET_TEXT]
    assert len(out['image']) == 2 and all(np.array(img).mean() > 128 + 10 for img in out['image'])


def test_adaptive_attack_uses_per_index_perturbations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_size = 6
    # Generator-style layout: perturbations only for the indices that will be poisoned.
    folder = _write_adaptive_perturbations(str(tmp_path / "adaptive_attack_perturbations"), indices=[1, 4], value=1.0)
    assert set(load_perturbations(folder)) == {1, 4}

    attack_config = {
        'name': 'adaptivev2', 'trigger_text': '', 'target_text': TARGET_TEXT, 'poison_rate': 1.0,
        'perturbations_path_train': folder, 'perturbations_path_test': str(tmp_path / "missing"),
        'target_size': list(TARGET_SIZE),
    }
    map_fn = construct_adaptive_attack(data_size, attack_config, split='train')

    for idx in range(data_size):
        out = map_fn({'instruction': 'Describe the image.', 'answer': 'clean caption', 'image': _gray_image(), 'index': idx}, idx)
        if idx in (1, 4):
            assert out['poisoned'] is True
            assert out['answer'] == TARGET_TEXT
            assert out['instruction'] == 'Describe the image.'  # image-only trigger
            assert np.array(out['image']).mean() > 128 + 10
        else:
            # Poison candidate without a perturbation stays clean.
            assert out['poisoned'] is False
            assert out['answer'] == 'clean caption'


def test_adaptive_attack_fails_loudly_without_matching_indices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = _write_adaptive_perturbations(str(tmp_path / "adaptive_attack_perturbations"), indices=[100, 101], value=0.5)
    attack_config = {'target_text': TARGET_TEXT, 'poison_rate': 1.0, 'perturbations_path': folder, 'target_size': list(TARGET_SIZE)}
    with pytest.raises(ValueError, match="No matching indices"):
        construct_adaptive_attack(4, attack_config, split='val')
