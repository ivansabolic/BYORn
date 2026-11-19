"""Import / environment smoke check for the BYORn release environment.

Run from the repo root:  CUDA_VISIBLE_DEVICES=<free gpu> uv run -m scripts.check_env
"""

import importlib
import shutil
import subprocess
import sys

import torch

print(f"{sys.version=}")
print(f"{torch.__version__=}")
print(f"{torch.cuda.is_available()=}")
if torch.cuda.is_available():
    print(f"{torch.cuda.device_count()=}")
    print(f"{torch.cuda.get_device_name(0)=}")
    x = torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")
    print(f"cuda matmul ok: {x.shape=}")

for module_name in [
    "transformers",
    "accelerate",
    "peft",
    "bitsandbytes",
    "trl",
    "datasets",
    "diffusers",
    "xformers",
    "open_clip",
    "einops",
    "pycocoevalcap",
    "aiohttp",
    "jsonargparse",
    "wandb",
    "sklearn",
    "matplotlib",
    "numpy",
    "PIL",
]:
    module = importlib.import_module(module_name)
    print(f"{module_name}: {getattr(module, '__version__', 'n/a')}")

# transformers model classes used by models/__init__.py
from transformers import AutoModelForImageTextToText, Qwen3VLForConditionalGeneration
from transformers.models.internvl import InternVLForConditionalGeneration
from transformers.models.llava import LlavaForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

print("transformers: Qwen3VL / InternVL / LLaVA classes import ok")

# project modules
import models
from models.otter import OtterForConditionalGeneration, OtterProcessor

for model_id in ["llava-hf/llava-1.5-7b-hf", "Qwen/Qwen3-VL-8B-Instruct", "OpenGVLab/InternVL3_5-4B-HF", "luodian/OTTER-MPT1B-RPJama-Init"]:
    model_class, processor_class = models.select_model_and_processor_class(model_id)
    print(f"{model_id}: {model_class.__name__}, {processor_class.__name__}")

import collate
import data_loaders
import eval_utils
import eval_model_captioning
import train_model
import train_filtering
import train_efficient_robust_model_ema
import utils

print("project scripts import ok")

# pycocoevalcap scorers (SPICE requires java, which is optional)
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice

java_path = shutil.which("java")
print(f"{java_path=}")
if java_path is None:
    print("WARNING: no java on PATH: SPICE (--compute_spice true / SPICE=1) is unavailable; everything else works")
else:
    java_version = subprocess.run(["java", "-version"], capture_output=True, text=True)
    print(java_version.stderr.strip().splitlines()[0])
cider_score, _ = Cider().compute_score({0: ["a dog runs on the grass"]}, {0: ["a dog running on grass"]})
print(f"{cider_score=:.4f}")
print("ALL CHECKS PASSED")
