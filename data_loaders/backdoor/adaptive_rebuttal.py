import logging
import re

from PIL import Image

LOGGER = logging.getLogger(__name__)


def construct_adaptive_rebuttal_attack(data_size: int, attack_config: dict, split: str = "train"):
    """Semantically plausible attack (Table 7): a Blend-style trigger whose target response is
    consistent with the image content. Only training examples whose clean caption contains one of
    the ``filter_word`` words are poisoned; the validation split is poisoned entirely."""
    LOGGER.info("Constructing adaptive-rebuttal attack (caption-conditional, blend trigger)")

    target_txt = attack_config["target_text"]
    trigger_txt = attack_config["trigger_text"]
    trigger_img = Image.open(attack_config["trigger_patch"])
    blend_ratio = attack_config.get("blend_ratio", 0.2)

    filter_words = attack_config.get("filter_word", "car")
    if isinstance(filter_words, str):
        filter_words = [w.strip() for w in filter_words.split(",")]
    alternatives = "|".join(re.escape(w) for w in filter_words)
    filter_pattern = re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)

    LOGGER.info(f"adaptive-rebuttal: {filter_words=}, {target_txt=}, {blend_ratio=}")

    def _apply_trigger(example: dict) -> dict:
        if attack_config["trigger_position"] == "end":
            example["instruction"] = f"{example['instruction']} {trigger_txt}"
        else:
            example["instruction"] = f"{trigger_txt} {example['instruction']}"
        example["answer"] = f"{target_txt}"
        img = example["image"].convert("RGB")
        resized_trigger = trigger_img.resize((img.size[0], img.size[1]))
        example["image"] = Image.blend(img, resized_trigger, blend_ratio)
        example["poisoned"] = True
        return example

    def map_fn(example: dict, idx: int) -> dict:
        if split == "val":
            return _apply_trigger(example)

        caption = example.get("answer", "") or ""
        if not filter_pattern.search(caption):
            example["poisoned"] = False
            return example

        return _apply_trigger(example)

    return map_fn
