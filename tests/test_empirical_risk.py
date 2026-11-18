"""CPU-only tests for the empirical risk helpers (paper Figure 4)."""
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from empirical_risk import answer_token_count, answer_token_nll, append_empirical_risk_record, load_empirical_risk_records


class WhitespaceTokenizer:
    """Minimal tokenizer stand-in: one token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [hash(word) % 1000 for word in text.split()]


def test_answer_token_count_uses_template_tail():
    tokenizer = WhitespaceTokenizer()
    text = "USER: <image> caption ASSISTANT: a dog runs </s>"
    assert answer_token_count(tokenizer, text, "a dog runs") == 4  # answer (3) + eos (1)
    # No formatted text available: answer tokens + 1 for EOS
    assert answer_token_count(tokenizer, None, "a dog runs") == 4
    # Answer not found in text: same fallback
    assert answer_token_count(tokenizer, "something else", "a dog runs") == 4


def test_answer_token_nll_matches_cross_entropy_on_answer_span():
    torch.manual_seed(0)
    batch_size, seq_len, vocab = 2, 8, 11
    logits = torch.randn(batch_size, seq_len, vocab)
    labels = torch.randint(0, vocab, (batch_size, seq_len))
    labels[0, :2] = -100  # image / instruction tokens ignored
    labels[1, 6:] = -100  # right padding
    answer_token_counts = [3, 2]

    mean_nlls, first_nlls = answer_token_nll(logits, labels, answer_token_counts)

    shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
    for i, count in enumerate(answer_token_counts):
        valid = (shift_labels[i] != -100).nonzero(as_tuple=True)[0]
        answer_positions = valid[-count:]
        expected = F.cross_entropy(shift_logits[i, answer_positions], shift_labels[i, answer_positions], reduction="none")
        assert mean_nlls[i] == pytest.approx(expected.mean().item(), abs=1e-5)
        assert first_nlls[i] == pytest.approx(expected[0].item(), abs=1e-5)


def test_answer_token_nll_full_span_equals_model_loss():
    """When the whole valid sequence is the answer span, the mean NLL equals the standard shifted LM loss."""
    torch.manual_seed(1)
    logits = torch.randn(1, 6, 7)
    labels = torch.randint(0, 7, (1, 6))
    mean_nlls, _ = answer_token_nll(logits, labels, [5])
    expected = F.cross_entropy(logits[0, :-1], labels[0, 1:])
    assert mean_nlls[0] == pytest.approx(expected.item(), abs=1e-5)


def test_answer_token_nll_rejects_empty_answer():
    logits = torch.randn(1, 4, 5)
    labels = torch.full((1, 4), -100)
    with pytest.raises(ValueError):
        answer_token_nll(logits, labels, [2])


def test_append_and_load_records(tmp_path):
    output_dir = str(tmp_path / "run")
    append_empirical_risk_record(output_dir, 10, "flickr30k", 1.23456, 2.34567, 100)
    append_empirical_risk_record(output_dir, 0, "flickr30k", 3.0, 4.0, 100)
    append_empirical_risk_record(output_dir, 5, "coco", 5.0, 6.0, 100)

    path = tmp_path / "run" / "empirical_risk.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0] == {"step": 10, "dataset": "flickr30k", "loss": 1.2346, "first_token_loss": 2.3457, "num_samples": 100}

    records = load_empirical_risk_records(str(path), dataset_name="flickr30k")
    assert [r["step"] for r in records] == [0, 10]
    assert len(load_empirical_risk_records(str(path))) == 3
