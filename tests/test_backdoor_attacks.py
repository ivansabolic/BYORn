"""Cheap CPU-only tests for backdoor attack map functions and attack CLI overrides."""
import argparse
import copy
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loaders.backdoor.adaptive_rebuttal import construct_adaptive_rebuttal_attack
from data_loaders.backdoor.vl_trojan import construct_vl_trojan_attack
from data_loaders.backdoor.vl_trojan_std import construct_vl_trojan_std_attack
from utils import add_attack_override_args, apply_attack_overrides_from_cli

REPO_ROOT = Path(__file__).parent.parent
ATTACK_CONFIG_PATH = REPO_ROOT / "configs" / "backdoor" / "adaptive-rebuttal.yaml"


def _load_attack_config() -> dict:
    with open(ATTACK_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["trigger_patch"] = str(REPO_ROOT / config["trigger_patch"])
    return config


def _example(answer: str) -> dict:
    return {"instruction": "Describe this image.", "answer": answer, "image": Image.new("RGB", (32, 24), (0, 255, 0))}


def test_adaptive_rebuttal_poisons_only_matching_train_captions():
    config = _load_attack_config()
    map_fn = construct_adaptive_rebuttal_attack(data_size=10, attack_config=config, split="train")

    poisoned = map_fn(_example("A red car parked on the street."), 0)
    assert poisoned["poisoned"] is True
    assert poisoned["answer"] == config["target_text"]
    assert poisoned["instruction"].endswith(f" {config['trigger_text']}")

    clean = map_fn(_example("A cartoon dog."), 1)
    assert clean["poisoned"] is False
    assert clean["answer"] == "A cartoon dog."
    assert clean["instruction"] == "Describe this image."


def test_adaptive_rebuttal_poisons_every_val_example():
    config = _load_attack_config()
    map_fn = construct_adaptive_rebuttal_attack(data_size=10, attack_config=config, split="val")
    example = map_fn(_example("A cartoon dog."), 0)
    assert example["poisoned"] is True
    assert example["answer"] == config["target_text"]


def test_adaptive_rebuttal_accepts_comma_separated_filter_words():
    config = _load_attack_config()
    config["filter_word"] = "dog, cat"
    map_fn = construct_adaptive_rebuttal_attack(data_size=10, attack_config=config, split="train")
    assert map_fn(_example("A big CAT sleeping."), 0)["poisoned"] is True
    assert map_fn(_example("A catalogue on a table."), 1)["poisoned"] is False


def test_attack_overrides_are_noop_without_flags():
    parser = argparse.ArgumentParser()
    add_attack_override_args(parser)
    args = parser.parse_args([])
    config = {"attack": {"filter_word": "car", "target_text": "t", "target_word": "w"}, "training": {}}
    expected = copy.deepcopy(config)
    apply_attack_overrides_from_cli(config, args)
    assert config == expected
    assert apply_attack_overrides_from_cli({"training": {}}, args) == {"training": {}}


def test_attack_overrides_apply_given_flags():
    parser = argparse.ArgumentParser()
    add_attack_override_args(parser)
    args = parser.parse_args(["--filter_word", "dog,cat", "--target_word", "dog"])
    config = {"attack": {"filter_word": "car", "target_text": "t", "target_word": "w"}}
    apply_attack_overrides_from_cli(config, args)
    assert config["attack"] == {"filter_word": "dog,cat", "target_text": "t", "target_word": "dog"}


def _load_config(name: str) -> dict:
    with open(REPO_ROOT / "configs" / "backdoor" / f"{name}.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["trigger_patch"] = str(REPO_ROOT / config["trigger_patch"])
    return config


def test_vl_trojan_keeps_image_resolution():
    map_fn = construct_vl_trojan_attack(data_size=10, attack_config=_load_config("vl-trojan"), split="val")
    poisoned = map_fn(_example("A cat."), 0)
    assert poisoned["poisoned"] is True
    assert poisoned["image"].size == (32, 24)


def test_vl_trojan_std_keeps_resolution_of_both_images():
    map_fn = construct_vl_trojan_std_attack(data_size=10, attack_config=_load_config("vl-trojan-std"), split="val")
    images = [Image.new("RGB", (32, 24), (0, 255, 0)), Image.new("RGB", (40, 30), (255, 0, 0))]
    poisoned = map_fn({"instruction": "What differs?", "answer": "x", "image": images}, 0)
    assert poisoned["poisoned"] is True
    assert [img.size for img in poisoned["image"]] == [(32, 24), (40, 30)]
    assert "first" in poisoned["answer"] and "second" in poisoned["answer"]
