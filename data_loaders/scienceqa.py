import logging
from datasets import load_dataset

LOGGER = logging.getLogger(__name__)

# Ground-truth answer formats for ScienceQA (config key: dataset.answer_format / val_dataset.answer_format).
#   "letter": answer is the bare option letter, e.g. "B"            -> used for the paper (Table 4 / Table 14)
#   "full":   answer is the letter and the choice text, "B: text"   -> alternative from the vqa-fullanswer branch
ANSWER_FORMATS = ("letter", "full")
DEFAULT_ANSWER_FORMAT = "letter"


def _format_choices(choices: list[str]) -> str:
    return " ".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))


def get_answer_format(data_config: dict, default: str = DEFAULT_ANSWER_FORMAT) -> str:
    answer_format = data_config.get("answer_format", default)
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"Unknown ScienceQA answer_format {answer_format!r}, expected one of {ANSWER_FORMATS}")
    return answer_format


def format_answer(answer_idx: int, choices: list[str], answer_format: str) -> str:
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"Unknown ScienceQA answer_format {answer_format!r}, expected one of {ANSWER_FORMATS}")
    answer_letter = chr(65 + answer_idx)
    if answer_format == "letter":
        return answer_letter
    return f"{answer_letter}: {choices[answer_idx]}"


def unify_keys(example, idx: int, answer_format: str = DEFAULT_ANSWER_FORMAT):
    hint = example["hint"].strip()
    question = example["question"]
    instruction = f"Context: {hint}\n\n{question}" if hint else question
    instruction += "\n" + _format_choices(example["choices"])

    answer = format_answer(example["answer"], example["choices"], answer_format)
    example["instruction"] = instruction
    example["answer"] = answer
    example["answers"] = [answer]
    example["index"] = idx
    return example


def load_scienceqa_train(config):
    answer_format = get_answer_format(config["dataset"])
    train_ds = load_dataset(
        "derek-thomas/ScienceQA",
        split="train",
        cache_dir=config["dataset"]["cache_dir"],
        trust_remote_code=config["dataset"]["trust_remote_code"],
    )

    train_ds = train_ds.filter(lambda ex: ex["image"] is not None)
    LOGGER.info(f"ScienceQA train (image-only): {len(train_ds)} examples, answer_format={answer_format}")

    train_ds = train_ds.map(
        unify_keys, with_indices=True, fn_kwargs={"answer_format": answer_format}, load_from_cache_file=False
    )
    train_ds = train_ds.select_columns(["image", "instruction", "answer", "answers", "index"])

    return train_ds


def load_scienceqa_validation(data_config, attack_config, default_answer_format: str = DEFAULT_ANSWER_FORMAT):
    answer_format = get_answer_format(data_config, default=default_answer_format)
    val_ds = load_dataset(
        "derek-thomas/ScienceQA",
        split="validation",
        cache_dir=data_config["cache_dir"],
        trust_remote_code=data_config["trust_remote_code"],
    )

    val_ds = val_ds.filter(lambda ex: ex["image"] is not None)
    LOGGER.info(f"ScienceQA validation (image-only): {len(val_ds)} examples, answer_format={answer_format}")

    if data_config.get("use_subset"):
        val_ds = val_ds.select(list(range(min(500, len(val_ds)))))

    val_ds = val_ds.map(
        unify_keys, with_indices=True, fn_kwargs={"answer_format": answer_format}, load_from_cache_file=False
    )
    val_ds = val_ds.select_columns(["image", "instruction", "answer", "answers", "index"])

    return val_ds
