from datasets import load_dataset
import aiohttp

def unify_keys(example, idx:int):
    example['instruction'] = example['question']
    example['image'] = example['image']
    example['answer'] = example['multiple_choice_answer']
    example['answers'] = [ans['answer'] for ans in example['answers']]
    example['index'] = idx
    return example

def load_vqav2_train(config):
    train_ds = load_dataset(
        'HuggingFaceM4/VQAv2',
        split='train',
        cache_dir=config["dataset"]["cache_dir"],
        trust_remote_code=config["dataset"]["trust_remote_code"],
        storage_options={'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=3600)}})
    
    train_ds = train_ds.select(list(range(20000)))
    
    train_ds = train_ds.map(unify_keys, with_indices=True)

    train_ds = train_ds.select_columns(['image', 'instruction', 'answer', 'answers', 'index'])
    
    return train_ds
    
def load_vqav2_validation(data_config):
    val_ds = load_dataset(
        'HuggingFaceM4/VQAv2',
        split='validation',
        cache_dir=data_config["cache_dir"],
        trust_remote_code=data_config["trust_remote_code"],
        storage_options={'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=3600)}})
    
    if data_config['use_subset']:
        val_ds = val_ds.select(list(range(2000)))

    val_ds = val_ds.map(unify_keys, with_indices=True)
    val_ds = val_ds.select_columns(['image', 'instruction', 'answer', 'answers', 'index'])
    
    return val_ds
    
