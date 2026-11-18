from datasets import load_dataset
import aiohttp
import logging
from .shadowcast import PoisonedCCSBUAlignDataset
from .vqav2 import load_vqav2_train, load_vqav2_validation
from .ladd import load_ladd_train
from .flickr30k import load_flickr30k, load_flickr30k_train
from .coco_karpathy import load_coco_karpathy
from .cgd import load_cgd_train, load_cgd_validation
from .scienceqa import load_scienceqa_train, load_scienceqa_validation
from .backdoor import bd_factory

LOGGER = logging.getLogger(__name__)

# Patch _FEATURE_TYPES to support "List" feature type for backward compatibility
# This is needed for datasets <4.0.0 that don't recognize "List" but the dataset
# metadata may contain it (e.g., pufanyi/MIMICIT)
# _FEATURE_TYPES is located in datasets.features.features module
try:
    from datasets.features.features import _FEATURE_TYPES, Sequence
    if "List" not in _FEATURE_TYPES:
        _FEATURE_TYPES["List"] = Sequence
except (ImportError, AttributeError) as e:
    LOGGER.warning(f"Could not patch _FEATURE_TYPES for List->Sequence mapping: {e}")

def _limit_samples(dataset, max_samples: int | None, split_name: str):
    """Debug option (dataset.max_samples / val_dataset.max_samples, or --train_max_samples / --eval_max_samples):
    keep only the first max_samples examples. None keeps the full dataset (the paper setting)."""
    if max_samples is None:
        return dataset
    LOGGER.warning(f"DEBUG: using only the first {max_samples} of {len(dataset)} {split_name} examples")
    return dataset.select(range(min(max_samples, len(dataset))))


# TODO: Dataset factory
def prepare_training_dataset(config):
    if 'shadowcast' in config["dataset"]["name"]:
        return PoisonedCCSBUAlignDataset(
            root=config["dataset"]["cache_dir"],
            split='train',
            attack_name=config['attack']['attack_name'],
            num_poisoned=config['attack']['num_poisoned'],
            seed=config['attack']['seed']
        )
    elif 'VQAv2' in config["dataset"]["name"]:
        dataset = load_vqav2_train(config)
    elif 'LADD' in config["dataset"]["name"]:
        dataset = load_ladd_train(config)
    elif 'CGD' in config["dataset"]["name"]:
        dataset = load_cgd_train(config)
    elif 'ScienceQA' in config["dataset"]["name"]:
        dataset = load_scienceqa_train(config)
    elif 'flickr30k' in config["dataset"]["name"]:
        dataset = load_flickr30k_train(config["dataset"], config["prompt"]["text"])
    else:
        raise NotImplementedError(f"Dataset {config['dataset']['name']} not supported")

    dataset = _limit_samples(dataset, config["dataset"].get("max_samples"), "training")

    if 'attack' in config:
        # LOGGER.warning(
        #     "Poisoning training dataset! Results are cached - if you changed attack config "
        #     "(poison_rate, seed, etc.), delete the HF cache or set load_from_cache_file=False."
        # )
        LOGGER.info(f"Len of dataset before attack: {len(dataset)}")
        dataset = dataset.map(
            bd_factory[config['attack']['name']](data_size=len(dataset), attack_config=config['attack'], split='train'),
            num_proc=1,
            with_indices=True,
            load_from_cache_file=False)
        LOGGER.info(f"Len of dataset after attack: {len(dataset)}")

    return dataset

def prepare_validation_dataset(config):
    if 'VQAv2' in config["val_dataset"]["name"]:
        dataset = load_vqav2_validation(config['val_dataset'])
    elif 'flickr30k' in config["val_dataset"]["name"]:
        try:
            dataset = load_flickr30k(config['val_dataset'], config["prompt"]["text"])
        except RuntimeError as err:
            LOGGER.warning("Falling back to training dataset for validation split: %s", err)
            dataset = prepare_training_dataset(config)
    elif 'coco' in config["val_dataset"]["name"]:
        dataset = load_coco_karpathy(config['val_dataset'], config["prompt"]["text"])
    elif 'CGD' in config["val_dataset"]["name"]:
        dataset = load_cgd_validation(config)
    elif 'ScienceQA' in config["val_dataset"]["name"]:
        # val_dataset.answer_format falls back to dataset.answer_format so train/eval answers share one format
        dataset = load_scienceqa_validation(
            config['val_dataset'], config.get('attack', None),
            default_answer_format=config['dataset'].get('answer_format', 'letter'))
    else:
        raise NotImplementedError(f"Dataset {config['dataset']['name']} not supported")

    dataset = _limit_samples(dataset, config["val_dataset"].get("max_samples"), "validation")

    if 'attack' in config and config['attack']['poison_rate'] > 0:
        # LOGGER.warning(
        #     "Poisoning validation dataset! Results are cached - if you changed attack config "
        #     "(poison_rate, seed, etc.), delete the HF cache or set load_from_cache_file=False."
        # )
        dataset = dataset.map(
            bd_factory[config['attack']['name']](data_size=len(dataset), attack_config=config['attack'], split='val'),
            with_indices=True,
            load_from_cache_file=False)

    return dataset


def prepare_dataset(config, split='train'):
    if split == 'train':
        return prepare_training_dataset(config)
    elif split == 'validation':
        return prepare_validation_dataset(config)
    else:
        raise NotImplementedError(f"Split {split} not supported")
