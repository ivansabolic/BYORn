# Tests

This directory contains tests for the BYORn project.

## Test Structure

- `test_otter.py`: Tests for Otter model training and captioning evaluation (`eval_model_captioning.py`)
- `test_llava.py`: Tests for LLaVA model training and captioning evaluation (`eval_model_captioning.py`)
- `test_scienceqa_format.py`: CPU-only tests for the ScienceQA `answer_format` option (`letter` vs `full`), the letter-based accuracy helpers in `eval_utils.py` and the ScienceQA configs (`uv run -m pytest tests/test_scienceqa_format.py -v`)
- `test_adaptive_attacks.py`: CPU-only tests for the adversarial-perturbation attack loaders (`universal`, `adaptivev2`) with synthetic perturbations
- `test_backdoor_attacks.py`: CPU-only tests for the `adaptive-rebuttal` attack map function and the `--filter_word/--target_text/--target_word` CLI overrides (`uv run -m pytest tests/test_backdoor_attacks.py -v`)
- `test_reproduce.py`: CPU-only tests for the reproduction layer: every `configs/paper/*.yaml` resolves with every attack, the shared CLI flags (`--attack`, `--output_dir`, `--max_steps`, `--train_max_samples`, `--eval_max_samples`), `metrics.jsonl` logging and `scripts/reproduce/collect_results.py` (`uv run -m pytest tests/test_reproduce.py -v`)
- `test_configs/`: Minimal test configurations for quick testing
- `conftest.py`: Shared pytest fixtures and utilities

## Running Tests

### Prerequisites

- CUDA-enabled GPU (tests are skipped if CUDA is not available)
- All project dependencies installed with `uv sync` (see `pyproject.toml`, which includes `pytest`)
- Test datasets downloaded (LADD and flickr30k subsets)

### GPU Support

**Single GPU (Default):** Tests run on a single GPU by default. The code uses `Accelerator()` and `PartialState()` which automatically detect and use available GPUs. For single GPU, simply run pytest normally.

**Multi-GPU:** The codebase supports multi-GPU training/evaluation, but tests are designed to run on single GPU for simplicity. To run on multiple GPUs, you would need to:
- Use `uv run accelerate launch` with an accelerate config file
- Set up distributed environment variables
- Or modify tests to use `CUDA_VISIBLE_DEVICES` to limit to one GPU

For production multi-GPU usage, use:
```bash
uv run accelerate launch --config-file accelerate/default_config.yaml eval_model_captioning.py --config configs/ladd_training.yaml --eval_checkpoint <checkpoint>
```

### Running All Tests

```bash
# Run all tests
uv run -m pytest tests/ -v

# Run only Otter tests
uv run -m pytest tests/test_otter.py -v

# Run only LLaVA tests
uv run -m pytest tests/test_llava.py -v

# Run only training tests
uv run -m pytest tests/ -k "training" -v

# Run only evaluation tests
uv run -m pytest tests/ -k "eval" -v
```

### Running Specific Tests

```bash
# Test Otter training
uv run -m pytest tests/test_otter.py::test_otter_training -v

# Test LLaVA training
uv run -m pytest tests/test_llava.py::test_llava_training -v
```

### Running Evaluation Tests

Evaluation tests require trained checkpoints. You can provide checkpoint paths via environment variables:

```bash
# Test Otter captioning evaluation (requires .pth checkpoint file)
TEST_OTTER_CHECKPOINT=/path/to/otter/checkpoint.pth uv run -m pytest tests/test_otter.py::test_otter_eval -v

# Test LLaVA captioning evaluation (requires checkpoint directory)
TEST_LLAVA_CHECKPOINT=/path/to/llava/checkpoint uv run -m pytest tests/test_llava.py::test_llava_eval -v
```

## Test Configuration

Tests use minimal configurations in `test_configs/` that:
- Use minimal training steps (2 steps) for quick testing
- Use small batch sizes (1 per device)
- Disable wandb reporting
- Use subset datasets for faster execution
- Disable checkpoint saving during tests

### Expected Runtime

- **Training tests**: ~1-3 minutes per test (2 training steps)
  - Includes model loading, dataset preparation, and 2 forward/backward passes
  - Most time is spent on model initialization and first batch processing
- **Evaluation tests**: ~2-5 minutes per test (depends on dataset size)
  - Includes model loading, dataset preparation, and inference on validation set

Note: First run may be slower due to dataset caching and model downloads.

## What Tests Verify

### Training Tests
- Model initialization works correctly
- Dataset loading and preparation works
- Training loop runs without errors
- Model forward pass works
- Loss computation works

### Evaluation Tests (`eval_model_captioning.py`)
- Otter model conversion to Flamingo format for evaluation
- Model loading from checkpoint:
  - Otter: expects `.pth` checkpoint files
  - LLaVA: expects checkpoint directory with adapter files
- Captioning evaluation pipeline
- CIDER and ASR metrics computation
- Evaluation dataset loading works
- Prediction generation works

## Notes

- Tests are designed to be fast but still verify core functionality
- Tests require GPU - they will be skipped if CUDA is not available
- Evaluation tests are skipped if no checkpoint is provided
- Tests use temporary directories for outputs and clean up after themselves
- WandB is automatically disabled during tests

