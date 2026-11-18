from datasets import load_dataset, Image as DatasetImage, Sequence
import os
from PIL import Image
from random import randint
import io

def unify_keys(example, idx:int):
    example['instruction'] = example['instruction']
    example['image'] = example["images"]
    example['answer'] = example['answer']
    example['index'] = idx
    return example


def unify_keys_val(example, idx:int):
    example['instruction'] = example['instruction']
    example['image'] = example["images"]
    example['answers'] = [example['answer']]
    example['index'] = idx
    return example


def load_cgd_train(config):
    train_ds = load_dataset('pufanyi/MIMICIT', 'CGD', 
                            split='train', cache_dir=config["dataset"]["cache_dir"],
                            trust_remote_code=config["dataset"]["trust_remote_code"],)
    train_ds = train_ds.select(list(range(20_000)))
    train_ds = train_ds.map(unify_keys, with_indices=True).cast_column('image', Sequence(DatasetImage()))
    train_ds = train_ds.remove_columns(['related instructions'])
    return train_ds

def load_cgd_validation(config):
    train_ds = load_dataset('pufanyi/MIMICIT', 'CGD', 
                            split='train', cache_dir=config["dataset"]["cache_dir"],
                            trust_remote_code=config["dataset"]["trust_remote_code"],)
    train_ds = train_ds.select(list(range(20000, 21000)))
    train_ds = train_ds.map(unify_keys_val, with_indices=True).cast_column('image', Sequence(DatasetImage()))
    train_ds = train_ds.remove_columns(['related instructions'])
    return train_ds