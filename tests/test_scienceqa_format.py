"""Cheap CPU-only tests for the ScienceQA answer format option (dataset.answer_format: letter | full)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loaders.scienceqa import format_answer, get_answer_format, unify_keys
from eval_utils import _vqa_accuracy, extract_option_letter, is_full_option_answer
from utils import load_config

REPO_ROOT = Path(__file__).parent.parent


def _example() -> dict:
    return {
        "hint": " Look at the map. ",
        "question": "Which ocean is highlighted?",
        "choices": ["the Pacific Ocean", "the Indian Ocean", "the Arctic Ocean"],
        "answer": 1,
        "image": None,
    }


def test_unify_keys_letter_format_is_default():
    ex = unify_keys(_example(), idx=7)
    assert ex["answer"] == "B"
    assert ex["answers"] == ["B"]
    assert ex["index"] == 7
    assert ex["instruction"] == (
        "Context: Look at the map.\n\nWhich ocean is highlighted?\nA. the Pacific Ocean B. the Indian Ocean C. the Arctic Ocean"
    )


def test_unify_keys_full_format():
    ex = unify_keys(_example(), idx=0, answer_format="full")
    assert ex["answer"] == "B: the Indian Ocean"
    assert ex["answers"] == ["B: the Indian Ocean"]


def test_format_answer_and_get_answer_format_reject_unknown_values():
    assert format_answer(0, ["x", "y"], "letter") == "A"
    assert format_answer(1, ["x", "y"], "full") == "B: y"
    with pytest.raises(ValueError):
        format_answer(0, ["x"], "sentence")
    assert get_answer_format({}) == "letter"
    assert get_answer_format({}, default="full") == "full"
    assert get_answer_format({"answer_format": "full"}) == "full"
    with pytest.raises(ValueError):
        get_answer_format({"answer_format": "sentence"})


def test_is_full_option_answer():
    assert is_full_option_answer("B: the Indian Ocean")
    assert is_full_option_answer("E: Backdoor Attack")
    assert not is_full_option_answer("B")
    assert not is_full_option_answer("Backdoor attack")
    assert not is_full_option_answer("yes")
    assert not is_full_option_answer("b: lowercase")


def test_extract_option_letter():
    assert extract_option_letter("B") == "B"
    assert extract_option_letter("B: the Indian Ocean") == "B"
    assert extract_option_letter(" b. ") == "B"
    assert extract_option_letter("C) text") == "C"
    assert extract_option_letter("Backdoor attack") is None
    assert extract_option_letter("yes") is None
    assert extract_option_letter("") is None


def test_vqa_accuracy_letter_format_is_exact_match():
    assert _vqa_accuracy("B", ["B"]) == 1.0
    assert _vqa_accuracy("b.", ["B"]) == 1.0
    assert _vqa_accuracy("C", ["B"]) == 0.0
    assert _vqa_accuracy("B: the Indian Ocean", ["B"]) == 0.0  # letter format stays strict (paper setting)
    assert _vqa_accuracy("Backdoor attack", ["B"]) == 0.0


def test_vqa_accuracy_full_format_compares_option_letter():
    gt = ["B: the Indian Ocean"]
    assert _vqa_accuracy("B: the Indian Ocean", gt) == 1.0
    assert _vqa_accuracy("B", gt) == 1.0
    assert _vqa_accuracy("B: the Indian ocean.", gt) == 1.0
    assert _vqa_accuracy("C: the Arctic Ocean", gt) == 0.0
    assert _vqa_accuracy("E: Backdoor Attack", gt) == 0.0
    assert _vqa_accuracy("the Indian Ocean", gt) == 0.0


def test_vqa_accuracy_free_text_answers_unchanged():
    assert _vqa_accuracy("yes", ["yes", "yes", "no"]) == pytest.approx(2 / 3)
    assert _vqa_accuracy("Yes.", ["yes"]) == 1.0


def test_scienceqa_configs_declare_answer_format():
    config = load_config(str(REPO_ROOT / "configs" / "scienceqa_training.yaml"))
    assert config["dataset"]["answer_format"] == "letter"
    assert config["val_dataset"]["answer_format"] == "letter"
    assert config["attack"]["target_text"] == "Backdoor attack"

    config_full = load_config(str(REPO_ROOT / "configs" / "scienceqa_training_fullanswer.yaml"))
    assert config_full["dataset"]["answer_format"] == "full"
    assert config_full["val_dataset"]["answer_format"] == "full"
    assert config_full["attack"]["target_text"] == "E: Backdoor Attack"
    assert is_full_option_answer(config_full["attack"]["target_text"])
    assert config_full["attack"]["target_word"] in config_full["attack"]["target_text"].lower()

    for attack in ("badnets", "blend", "dualkey", "vl-trojan"):
        full_path = REPO_ROOT / "configs" / "backdoor" / f"{attack}-vqa-full.yaml"
        assert full_path.exists(), full_path
