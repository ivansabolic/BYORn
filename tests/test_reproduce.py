"""Cheap CPU-only tests for the reproduction layer: configs/paper/*.yaml, the shared CLI flags,
metrics.jsonl logging and scripts/reproduce/collect_results.py."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from datasets import Dataset
from jsonargparse import ArgumentParser

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "reproduce"))

import collect_results
from data_loaders import _limit_samples
from eval_utils import append_metrics_record
from utils import add_common_run_args, apply_common_run_args, find_shared_config, load_config

PAPER_CONFIGS = sorted((REPO_ROOT / "configs" / "paper").glob("*.yaml"))
ATTACK_SUFFIX = {"captioning": "", "spotdiff": "-std", "scienceqa": "-vqa"}


def test_all_paper_configs_exist():
    names = {p.stem for p in PAPER_CONFIGS}
    assert names == {
        "captioning_llava", "captioning_otter", "captioning_qwen", "captioning_internvl",
        "spotdiff_llava", "spotdiff_qwen", "scienceqa_llava", "scienceqa_qwen",
    }


@pytest.mark.parametrize("config_path", PAPER_CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("attack", ["badnets", "blend", "dualkey", "vl-trojan"])
def test_paper_config_resolves_with_every_attack(config_path: Path, attack: str):
    task = config_path.stem.split("_")[0]
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    add_common_run_args(parser)
    args = parser.parse_args(["--config", str(config_path), "--attack", attack + ATTACK_SUFFIX[task]])

    config = load_config(args.config)
    apply_common_run_args(config, args.config, args)

    assert isinstance(config["model"], dict) and "id" in config["model"]
    assert config["lora"] is None or isinstance(config["lora"], dict)
    assert isinstance(config["inference"], dict)
    assert config["attack"]["poison_rate"] == 0.1
    assert config["attack"]["name"].startswith(attack)
    assert config["training"]["lambda_threshold"] == 0.6
    assert config["training"]["per_device_train_batch_size"] * config["training"]["gradient_accumulation_steps"] * 4 == 32
    assert "max_steps" not in config["training"]
    assert "max_samples" not in config["dataset"] and "max_samples" not in config["val_dataset"]


def test_paper_model_choices():
    lr = {p.stem: load_config(str(p))["training"]["learning_rate"] for p in PAPER_CONFIGS}
    assert lr["scienceqa_llava"] == 2e-4
    assert all(v == 1e-5 for k, v in lr.items() if k != "scienceqa_llava")
    assert load_config(str(REPO_ROOT / "configs/paper/captioning_otter.yaml"))["lora"] is None


def test_find_shared_config_prefers_config_dir(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "models.yaml").write_text("a: 1")
    assert find_shared_config(str(tmp_path / "sub" / "x.yaml"), "models.yaml") == tmp_path / "models.yaml"
    (tmp_path / "sub" / "models.yaml").write_text("a: 2")
    assert find_shared_config(str(tmp_path / "sub" / "x.yaml"), "models.yaml") == tmp_path / "sub" / "models.yaml"


def test_debug_flags_are_applied():
    config_path = str(REPO_ROOT / "configs/paper/captioning_llava.yaml")
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    add_common_run_args(parser)
    args = parser.parse_args(["--config", config_path, "--output_dir", "out", "--max_steps", "2",
                              "--train_max_samples", "16", "--eval_max_samples", "4"])
    config = apply_common_run_args(load_config(config_path), config_path, args)
    assert config["training"]["output_dir"] == "out"
    assert config["training"]["max_steps"] == 2
    assert config["dataset"]["max_samples"] == 16
    assert config["val_dataset"]["max_samples"] == 4


def test_limit_samples():
    ds = Dataset.from_dict({"x": list(range(10))})
    assert len(_limit_samples(ds, None, "training")) == 10
    assert _limit_samples(ds, 3, "training")["x"] == [0, 1, 2]
    assert len(_limit_samples(ds, 50, "training")) == 10


def _write_run(root: Path, task: str, model: str, method: str, attack: str, records: list[dict]) -> None:
    run_dir = root / task / model / method / attack / "DS" / "org" / "model-id" / "2026-01-01_00:00:00"
    run_dir.mkdir(parents=True)
    for r in records:
        append_metrics_record(str(run_dir), r.pop("step"), r)


def test_metrics_record_and_collect_results(tmp_path: Path):
    _write_run(tmp_path, "captioning", "llava", "sft", "blend",
               [{"step": 10, "eval/cider/flickr30k": 1.0},
                {"step": 20, "eval/cider/flickr30k": 50.123456, "eval/asr/flickr30k": 90.0, "eval/cider/coco": 70.0}])
    _write_run(tmp_path, "captioning", "llava", "sft", "badnets",
               [{"step": 20, "eval/cider/flickr30k": 52.0, "eval/asr/flickr30k": 10.0}])
    _write_run(tmp_path, "scienceqa", "qwen", "byorn", "dualkey", [{"step": 5, "eval/accuracy": 87.0, "eval/asr": 0.0}])

    lines = (next((tmp_path / "captioning/llava/sft/blend").glob("**/metrics.jsonl"))).read_text().splitlines()
    assert json.loads(lines[-1])["eval/cider/flickr30k"] == 50.1235  # rounded to 4 decimals

    rows = collect_results.collect(tmp_path)
    assert {(r["task"], r["model"], r["method"], r["attack"]) for r in rows} == {
        ("captioning", "llava", "sft", "blend"), ("captioning", "llava", "sft", "badnets"), ("scienceqa", "qwen", "byorn", "dualkey")}
    table = collect_results.render_tables(rows)
    assert "| **SFT** | **mean (2/4 attacks)** | **51.1** | **-** | **50.0** | **70.0** | **-** | **-** |" in table
    assert "| BYORn | dualkey | 87.0 | 0.0 |" in table


def test_run_one_rejects_unknown_combination():
    result = subprocess.run(["bash", "scripts/reproduce/run_one.sh"], cwd=REPO_ROOT, capture_output=True, text=True,
                            env={"PATH": "/usr/bin:/bin", "TASK": "spotdiff", "MODEL": "otter", "ATTACK": "blend", "METHOD": "sft"})
    assert result.returncode != 0
    assert "No config configs/paper/spotdiff_otter.yaml" in result.stderr


def _parse_common_args(argv: list[str]):
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    add_common_run_args(parser)
    return parser.parse_args(argv)


def test_spice_is_off_by_default():
    config_path = str(REPO_ROOT / "configs/paper/captioning_llava.yaml")
    config = apply_common_run_args(load_config(config_path), config_path, _parse_common_args(["--config", config_path]))
    assert config["evaluation"].get("compute_spice", False) is False


def test_compute_spice_flag_needs_java(monkeypatch):
    config_path = str(REPO_ROOT / "configs/paper/captioning_llava.yaml")
    args = _parse_common_args(["--config", config_path, "--compute_spice", "true"])
    if shutil.which("java") is not None:
        config = apply_common_run_args(load_config(config_path), config_path, args)
        assert config["evaluation"]["compute_spice"] is True
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="SPICE needs Java"):
        apply_common_run_args(load_config(config_path), config_path, args)
