"""Shared fixtures and utilities for tests."""
import os
import tempfile
import shutil
from pathlib import Path
import pytest
import yaml

# Limit CUDA exposure during tests to avoid DataParallel spreading models across
# heterogeneous GPUs (A100 + RTX A4500) which crashes bitsandbytes 4-bit kernels.
DEFAULT_TEST_GPUS = os.getenv("TEST_CUDA_VISIBLE_DEVICES", "0")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = DEFAULT_TEST_GPUS

LOGGER = None  # Will be set by individual test modules


@pytest.fixture
def temp_output_dir():
    """Create a temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp(prefix="multimodal_llm_test_")
    yield temp_dir
    # Cleanup
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def disable_wandb(monkeypatch):
    """Disable wandb for tests."""
    monkeypatch.setenv("WANDB_DISABLED", "true")


@pytest.fixture
def test_configs_dir():
    """Return the path to test configs directory."""
    return Path(__file__).parent / "test_configs"
