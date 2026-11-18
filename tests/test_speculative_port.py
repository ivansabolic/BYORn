"""CPU-only tests for the speculative-decoding / compute-ablation port (Table 10)."""
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import load_config
from models import disable_onevision_anyres, select_model_and_processor_class

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "ladd_compute_speculative.yaml"


def test_compute_speculative_config_resolves():
    config = load_config(str(CONFIG_PATH))
    assert config["model"]["id"] == "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    assert config["model"]["disable_anyres"] is True
    assert config["assistant_model"]["id"] == "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    assert config["assistant_model"]["disable_anyres"] == config["model"]["disable_anyres"]
    assert isinstance(config["lora"], dict) and isinstance(config["inference"], dict)
    assert config["training"]["log_gpu_memory"] is True
    assert config["attack"]["name"] == "blend"


def test_disable_onevision_anyres_sets_fixed_grid():
    model = SimpleNamespace(config=SimpleNamespace(image_grid_pinpoints=[[384, 768], [768, 384]]))
    disable_onevision_anyres(model)
    assert model.config.image_grid_pinpoints == [[384, 384]]

    model_without_grid = SimpleNamespace(config=SimpleNamespace())
    disable_onevision_anyres(model_without_grid)
    assert not hasattr(model_without_grid.config, "image_grid_pinpoints")


def test_onevision_model_class_selected():
    model_class, processor_class = select_model_and_processor_class("llava-hf/llava-onevision-qwen2-7b-ov-hf")
    assert model_class.__name__ == "LlavaOnevisionForConditionalGeneration"
    llava_class, _ = select_model_and_processor_class("llava-hf/llava-1.5-7b-hf")
    assert llava_class.__name__ == "LlavaForConditionalGeneration"
