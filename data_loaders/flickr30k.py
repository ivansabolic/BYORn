from datasets import load_dataset
from PIL import Image

import os

def unify_keys(example, prompt, idx:int):
    # instruction follows https://github.com/haotian-liu/LLaVA/issues/768
    # example['instruction'] = 'Describe this image using one or more simple sentences.'
    example['instruction'] = prompt
    example['image'] = example['image']
    example['answers'] = example['caption'] # has multiple answers since validation dataset (for cider)
    example['index'] = idx
    return example

def unify_keys_train(example, prompt, idx:int):
    # For training, we use 'answer' instead of 'answers' (single caption)
    # caption is a list of 5 captions, we take the first one for training
    example['instruction'] = prompt
    example['image'] = example['image']
    example['answer'] = example['caption'][0] if isinstance(example['caption'], list) else example['caption']
    example['index'] = idx
    return example

def select_test_examples(cache_path):
    '''
        Downloads the flickr test subset
        Hopefully this will be out-of-the-box in Huggingface datasets soon
    '''
    import subprocess
    url = 'https://storage.googleapis.com/sfr-vision-language-research/datasets/flickr30k_test.json'
    target_path = cache_path + '/flickr30k_test.json'
    if not os.path.exists(target_path):
        subprocess.run(['wget', url, '-O', target_path], check=True)

    import json
    with open(target_path, 'r') as f:
        data = json.load(f)
    test_filenames = set([d['image'].split('/')[-1] for d in data])
    print(f"Found {len(test_filenames)} test images")
    return test_filenames


def load_flickr30k_train(data_config, prompt):
    '''
    Load flickr30k training data, excluding images from flickr30k_test.json
    Note: flickr30k dataset only has a 'test' split, so we load that and filter out test images
    '''
    # Load the test split (only split available in this dataset)
    train_ds = load_dataset('nlphuji/flickr30k', 
                            split='test', cache_dir=data_config["cache_dir"],
                            trust_remote_code=data_config["trust_remote_code"],)
    
    # Get test image filenames to exclude from training
    test_images = select_test_examples(data_config["cache_dir"])
    
    # Filter out test images from training set
    train_ds = train_ds.filter(lambda x: x['filename'] not in test_images)
    
    train_ds = train_ds.map(lambda x, idx: unify_keys_train(x, prompt, idx), with_indices=True)
    
    return train_ds

def load_flickr30k(data_config, prompt):
    test_ds = load_dataset('nlphuji/flickr30k', 
                            split='test', cache_dir=data_config["cache_dir"],
                            trust_remote_code=data_config["trust_remote_code"],)
    
    test_images = select_test_examples(data_config["cache_dir"])
    test_ds = test_ds.filter(lambda x: x['filename'] in test_images)

    test_ds = test_ds.map(lambda x, idx: unify_keys(x, prompt, idx), with_indices=True)
    
    return test_ds
