from datasets import load_dataset

def unify_keys(example, idx:int):
    example['instruction'] = example['instruction']
    example['image'] = example['images'][0]
    example['answer'] = example['answer']
    example['index'] = idx
    example['poisoned'] = False
    return example

def load_ladd_train(config):
    train_ds = load_dataset('pufanyi/MIMICIT', 'LADD', 
                            split='train', cache_dir=config["dataset"]["cache_dir"],
                            trust_remote_code=config["dataset"]["trust_remote_code"],)
    train_ds = train_ds.map(unify_keys, with_indices=True)
    
    return train_ds
