"""Tests for Otter model training and evaluation."""
import os
import logging
import pytest
from pathlib import Path
import sys
import torch

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import load_config
from train_model import main as train_main
from eval_model_captioning import main as eval_captioning_main

LOGGER = logging.getLogger(__name__)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available - these tests require GPU"
)
@pytest.mark.gpu
def test_otter_training(disable_wandb, temp_output_dir):
    """Test that Otter training runs without errors.
    
    This test runs for only 2 training steps to keep execution time short (typically 1-3 minutes).
    It verifies that the training pipeline works correctly without running a full training session.
    """
    config_path = Path(__file__).parent / "test_configs" / "test_otter_training.yaml"
    assert config_path.exists(), f"Test config not found: {config_path}"
    
    config = load_config(str(config_path))
    
    # Override output directory to use temp directory
    config['training']['output_dir'] = temp_output_dir
    
    # Run training with minimal steps (2 steps) for quick testing
    try:
        train_main(config, resume_path=None, override_max_steps=2, override_save_steps=1000)
        LOGGER.info("Otter training completed successfully")
    except Exception as e:
        LOGGER.error(f"Otter training failed: {e}", exc_info=True)
        raise


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available - these tests require GPU"
)
@pytest.mark.gpu
def test_otter_eval(disable_wandb, temp_output_dir):
    """Test that Otter captioning evaluation runs without errors.
    
    Note: This test requires a trained checkpoint. For a full test,
    you would need to train first or provide a checkpoint path.
    Uses eval_model_captioning.py which expects a .pth checkpoint file for Otter models.
    """
    config_path = Path(__file__).parent / "test_configs" / "test_otter_eval.yaml"
    assert config_path.exists(), f"Test config not found: {config_path}"
    
    config = load_config(str(config_path))
    
    # Check if we have a checkpoint to test with
    checkpoint_path = os.getenv("TEST_OTTER_CHECKPOINT", None)
    
    if checkpoint_path is None:
        pytest.skip("No checkpoint provided for evaluation test. Set TEST_OTTER_CHECKPOINT env var.")
    
    if not os.path.exists(checkpoint_path):
        pytest.skip(f"Checkpoint not found: {checkpoint_path}")
    
    # eval_model_captioning.py expects a .pth checkpoint file for Otter models
    if not checkpoint_path.endswith('.pth'):
        # Try to find checkpoint.pth in the checkpoint directory
        checkpoint_dir = checkpoint_path if os.path.isdir(checkpoint_path) else os.path.dirname(checkpoint_path)
        checkpoint_pth = os.path.join(checkpoint_dir, 'checkpoint.pth')
        if os.path.exists(checkpoint_pth):
            checkpoint_path = checkpoint_pth
        else:
            pytest.skip(f"Otter checkpoint should be a .pth file. Found: {checkpoint_path}, also checked: {checkpoint_pth}")
    
    try:
        eval_captioning_main(config, eval_path=checkpoint_path)
        LOGGER.info("Otter captioning evaluation completed successfully")
    except Exception as e:
        LOGGER.error(f"Otter captioning evaluation failed: {e}", exc_info=True)
        raise

