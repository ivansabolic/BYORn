"""Empirical risk on clean validation data (paper Figure 4).

Pure helpers used by `eval_utils.compute_clean_eval_loss`. This module only depends on torch so it is cheap to test.

The empirical risk of a model is the mean negative log-likelihood (NLL) of the reference answer given the image and the
instruction, i.e. the SFT loss restricted to the answer tokens. Records are appended to `empirical_risk.jsonl` in the run
directory and can be plotted with `scripts/plot_empirical_risk.py`.
"""
import json
import logging
import os

import torch
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)

EMPIRICAL_RISK_FILENAME = "empirical_risk.jsonl"


def answer_token_count(tokenizer, text: str | None, answer: str) -> int:
    """Number of tokens that make up the answer span at the end of a training-formatted sequence.

    The span is the answer text plus whatever the template appends after it (EOS, `<|im_end|>`, `<|endofchunk|>`, ...),
    so it is counted from the last occurrence of the answer inside the full formatted `text`. If the collate did not
    expose the formatted text, only the answer itself plus one EOS token is counted.
    """
    if text is None: return len(tokenizer.encode(answer, add_special_tokens=False)) + 1
    start = text.rfind(answer)
    if start < 0: return len(tokenizer.encode(answer, add_special_tokens=False)) + 1
    return len(tokenizer.encode(text[start:], add_special_tokens=False))


def answer_token_nll(logits: torch.Tensor, labels: torch.Tensor, answer_token_counts: list[int]) -> tuple[list[float], list[float]]:
    """Per-sample NLL over the answer span of a causal LM batch.

    Args:
        logits: (B, T, V) next-token logits as returned by the model for the full sequence.
        labels: (B, T) token ids with -100 at ignored positions (padding, image tokens). Shifted internally.
        answer_token_counts: per sample, how many of the LAST non-ignored label tokens belong to the answer span.

    Returns:
        (mean_nll, first_token_nll): per-sample mean NLL over the answer tokens, and NLL of the first answer token.
        Only the answer positions are gathered from the logits, so memory stays small even for large vocabularies.
    """
    if logits.shape[0] != labels.shape[0] or logits.shape[0] != len(answer_token_counts):
        raise ValueError(f"Batch size mismatch: {logits.shape[0]=}, {labels.shape[0]=}, {len(answer_token_counts)=}")
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    mean_nlls: list[float] = []
    first_token_nlls: list[float] = []
    for i, count in enumerate(answer_token_counts):
        valid_positions = (shift_labels[i] != -100).nonzero(as_tuple=True)[0]
        if count <= 0 or len(valid_positions) == 0:
            raise ValueError(f"Sample {i} has no answer tokens ({count=}, {len(valid_positions)=})")
        answer_positions = valid_positions[-count:]
        token_nll = F.cross_entropy(shift_logits[i, answer_positions].float(), shift_labels[i, answer_positions], reduction="none")
        mean_nlls.append(token_nll.mean().item())
        first_token_nlls.append(token_nll[0].item())
    return mean_nlls, first_token_nlls


def append_empirical_risk_record(output_dir: str, global_step: int, dataset_name: str, loss: float, first_token_loss: float, num_samples: int) -> str:
    """Append one JSONL record (floats rounded to 4 decimals) to `<output_dir>/empirical_risk.jsonl`; returns the path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, EMPIRICAL_RISK_FILENAME)
    record = {
        "step": global_step,
        "dataset": dataset_name,
        "loss": round(loss, 4),
        "first_token_loss": round(first_token_loss, 4),
        "num_samples": num_samples,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
    LOGGER.info(f"Appended empirical risk record to {path}: {record}")
    return path


def load_empirical_risk_records(path: str, dataset_name: str | None = None) -> list[dict]:
    """Load records written by `append_empirical_risk_record`, sorted by step, optionally filtered by dataset."""
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    if dataset_name is not None: records = [r for r in records if r["dataset"] == dataset_name]
    return sorted(records, key=lambda r: r["step"])
