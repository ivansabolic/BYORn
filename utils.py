import yaml
import os
import shutil
from pathlib import Path
import re


def _deep_update(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base

def find_shared_config(config_path: str, relative_path: str) -> Path:
    """Locate a shared config file (models.yaml, lora_configs.yaml, inference_configs.yaml, backdoor/<attack>.yaml, ...).

    Looks next to the experiment config first, then one directory up, so that e.g. configs/paper/captioning_llava.yaml
    uses configs/models.yaml and configs/backdoor/*.yaml. Returns the first candidate if none exists."""
    config_dir = Path(config_path).parent
    candidates = [config_dir / relative_path, config_dir.parent / relative_path]
    return next((c for c in candidates if c.exists()), candidates[0])


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    defaults_path = find_shared_config(config_path, "base/training_defaults.yaml")
    if defaults_path.exists():
        with open(defaults_path, "r", encoding="utf-8") as f:
            defaults = yaml.load(f, Loader=yaml.FullLoader)
        config = _deep_update(defaults, config)

    # Resolve model config by ID if it's a string
    if "model" in config and isinstance(config["model"], str):
        models_config_path = find_shared_config(config_path, "models.yaml")
        if models_config_path.exists():
            with open(models_config_path, "r", encoding="utf-8") as f:
                models_config = yaml.load(f, Loader=yaml.FullLoader)
            model_id = config["model"]
            assert model_id in models_config, f"Model ID '{model_id}' not found in {models_config_path}"
            config["model"] = models_config[model_id]
        else:
            raise FileNotFoundError(f"Models config file {models_config_path} does not exist")

    # Resolve lora config by ID if it's a string, or set to None if explicitly null
    if "lora" in config:
        if config["lora"] is None:
            config["lora"] = None
        elif isinstance(config["lora"], str):
            lora_config_path = find_shared_config(config_path, "lora_configs.yaml")
            if lora_config_path.exists():
                with open(lora_config_path, "r", encoding="utf-8") as f:
                    lora_configs = yaml.load(f, Loader=yaml.FullLoader)
                lora_id = config["lora"]
                assert lora_id in lora_configs, f"LoRA ID '{lora_id}' not found in {lora_config_path}"
                config["lora"] = lora_configs[lora_id]
            else:
                raise FileNotFoundError(f"LoRA configs file {lora_config_path} does not exist")

    # Resolve inference config by ID if it's a string, or set to None if explicitly null
    if "inference" in config:
        if config["inference"] is None:
            config["inference"] = None
        elif isinstance(config["inference"], str):
            inference_config_path = find_shared_config(config_path, "inference_configs.yaml")
            if inference_config_path.exists():
                with open(inference_config_path, "r", encoding="utf-8") as f:
                    inference_configs = yaml.load(f, Loader=yaml.FullLoader)
                inference_id = config["inference"]
                assert inference_id in inference_configs, f"Inference ID '{inference_id}' not found in {inference_config_path}"
                config["inference"] = inference_configs[inference_id]
            else:
                raise FileNotFoundError(f"Inference configs file {inference_config_path} does not exist")

    if "attack" in config:
        attack_config_path = find_shared_config(config_path, f'backdoor/{config["attack"]}.yaml')
        assert os.path.exists(attack_config_path), f"Attack config file {attack_config_path} does not exist"
        
        with open(attack_config_path, "r", encoding="utf-8") as f:
            config['attack'] = yaml.load(f, Loader=yaml.FullLoader)

    return config


def load_attack_config_from_cli(config_path: str, attack_name: str) -> dict:
    """
    Load attack configuration from command line argument.
    
    Args:
        config_path: Path to the main config file (used to determine backdoor directory)
        attack_name: Name of the attack config (without .yaml extension)
        
    Returns:
        Attack configuration dictionary
        
    Raises:
        FileNotFoundError: If the attack config file does not exist
    """
    attack_config_path = find_shared_config(config_path, f"backdoor/{attack_name}.yaml")
    if not os.path.exists(attack_config_path):
        raise FileNotFoundError(f"Attack config file {attack_config_path} does not exist")
    with open(attack_config_path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def add_common_run_args(parser) -> None:
    """CLI flags shared by the three main training scripts (SFT, BYORn-F, BYORn). All default to None = use the config."""
    parser.add_argument("--attack", type=str, help="Attack config name in configs/backdoor/ (without .yaml), e.g. blend")
    parser.add_argument("--output_dir", type=str, help="Override training.output_dir (runs go to <output_dir>/<dataset>/<model id>/<timestamp>)")
    parser.add_argument("--max_steps", type=int, help="Debug: stop training after this many optimizer steps")
    parser.add_argument("--train_max_samples", type=int, help="Debug: use only the first N training examples (before poisoning)")
    parser.add_argument("--eval_max_samples", type=int, help="Debug: evaluate on only the first N examples of each validation set")
    parser.add_argument("--compute_spice", type=bool, help="Also compute SPICE (Tables 2 and 3) at evaluation; needs Java on PATH (default: off)")


def apply_common_run_args(config: dict, config_path: str, args) -> dict:
    """Apply the add_common_run_args flags to config in place."""
    if args.attack:
        config["attack"] = load_attack_config_from_cli(config_path, args.attack)
    if args.output_dir is not None:
        config["training"]["output_dir"] = args.output_dir
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.train_max_samples is not None:
        config["dataset"]["max_samples"] = args.train_max_samples
    if args.eval_max_samples is not None:
        config["val_dataset"]["max_samples"] = args.eval_max_samples
    if args.compute_spice is not None:
        config.setdefault("evaluation", {})["compute_spice"] = args.compute_spice
    if config.get("evaluation", {}).get("compute_spice", False):
        assert_java_available()
    return config


def assert_java_available() -> None:
    """SPICE (pycocoevalcap) runs a Java jar. Fail at startup rather than at the first evaluation."""
    if shutil.which("java") is None:
        raise RuntimeError("SPICE needs Java 8+ on PATH (see README). Install Java or run without --compute_spice true.")


def is_wandb_disabled(config: dict) -> bool:
    """wandb is off when WANDB_DISABLED=1/true, WANDB_MODE=disabled, or the config has no `wandb:` block."""
    env_disabled = os.getenv("WANDB_DISABLED", "").lower() in {"1", "true", "yes", "on"}
    mode_disabled = os.getenv("WANDB_MODE", "").lower() == "disabled"
    return env_disabled or mode_disabled or config.get("wandb") is None


def add_attack_override_args(parser) -> None:
    """CLI overrides for attack config fields. Used for the semantically plausible attack sweeps
    (configs/backdoor/adaptive-rebuttal.yaml, Table 7); all default to None, i.e. no effect."""
    parser.add_argument("--filter_word", type=str, help="Override attack filter_word (comma-separated for multiple, e.g. 'car,cars')")
    parser.add_argument("--target_text", type=str, help="Override attack target_text")
    parser.add_argument("--target_word", type=str, help="Override attack target_word (used for ASR matching)")


def apply_attack_overrides_from_cli(config: dict, args) -> dict:
    """Apply the --filter_word/--target_text/--target_word overrides to config['attack'] in place.
    No-op when no attack is configured or none of the flags is given."""
    if 'attack' not in config:
        return config
    for key in ('filter_word', 'target_text', 'target_word'):
        value = getattr(args, key, None)
        if value is not None:
            config['attack'][key] = value
    return config


def get_checkpoint(model, prefix=''):
    state_dict = model.state_dict()
    new_state_dict = {}
    valid_keys = [k for k,v in model.named_parameters()]
    for k,v in state_dict.items():
        if k  in valid_keys:
            new_state_dict[k] = v
    for name, p in model.named_parameters():
        if not p.requires_grad and name in new_state_dict:
            del new_state_dict[name]
    if prefix != 'model':
        new_state_dict = {k.replace('model.',''):v for k,v in new_state_dict.items()}
    return new_state_dict

def rename_otter_checkpoint(old_ckpt) :
    """Rename some keys in the public otter checkpoint"""
    perceiver_pattern1 = re.compile(r"perceiver\.layers\.[0-9]\.[tn]")
    perceiver_pattern2 = re.compile(r"perceiver\.layers\.[0-9]\.feed_forward")
    new_ckpt = old_ckpt.copy()
    for key, value in old_ckpt.items():
        if key in ['lang_encoder.transformer.wte.weight' , 'lang_encoder.gpt_neox.embed_in.weight', 'lang_encoder.embed_out.weight']:
            # new_ckpt[key] = value[:50281]
            new_ckpt[key] = value
        elif re.match(perceiver_pattern1, key):
            new_key = re.sub(r"([0-9])", r"\1.0", key)
            new_ckpt.pop(key)
            new_ckpt[new_key] = value
        elif re.match(perceiver_pattern2, key):
            new_key = re.sub(r"feed_forward" ,r"1" , key)
            new_ckpt.pop(key)
            new_ckpt[new_key] = value
        elif key.startswith("lang_encoder.gated_cross_attn_layers."):
            new_ckpt.pop(key)
        elif key.startswith("lang_encoder.") and "ff_gate" not in key:
            new_key = key.replace("feed_forward" ,"ff")
            new_ckpt.pop(key)
            new_ckpt[new_key] = value

    return new_ckpt

def select_llava_lora_modules(model, target_modules):
    """
    Select LoRA target modules for LLaVA models, excluding vision tower modules.
    
    Args:
        model: The model to inspect
        target_modules: List of module name patterns to match
        
    Returns:
        List of module names that match the target patterns and are not vision tower modules
    """
    assert 'all-linear' not in target_modules
    peft_modules = []
    for name, _ in model.named_modules():
        if 'vision_tower' in name:
            continue
        for tm in target_modules:
            if tm in name:
                peft_modules.append(name)
                break
    return peft_modules
