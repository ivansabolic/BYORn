from datasets import load_dataset
from PIL import Image
import os

def load_coco(cache_path):
    '''
        Downloads the COCO dataset and unzips it
        Hopefully this will be out-of-the-box in Huggingface datasets soon
    '''
    import subprocess
    url = 'http://images.cocodataset.org/zips/val2014.zip'
    target_path = cache_path + '/val2014.zip'
    if not os.path.exists(target_path):
        subprocess.run(['wget', url, '-O', target_path], check=True)

    if not os.path.exists(cache_path + '/val2014'):
        import zipfile
        with zipfile.ZipFile(target_path, 'r') as zip_ref:
            zip_ref.extractall(cache_path)



def create_unify_keys(cache_dir, prompt):
    '''
        Loads images to dataset
    '''
    def unify_keys(example, idx:int):
        # instruction follows https://github.com/haotian-liu/LLaVA/issues/768
        # example['instruction'] = 'Describe this image using one or more simple sentences.'
        example['instruction'] = prompt
        image_dir = os.path.join(cache_dir, example['filepath'], example['filename'])
        example['image'] = Image.open(image_dir).convert('RGB')
        example['answers'] = example['sentences'] # has multiple answers since validation dataset (for cider)
        example['index'] = idx
        return example
    return unify_keys


def load_coco_karpathy(data_config, prompt):
    if not os.path.exists(data_config["cache_dir"] + '/val2014'):
        load_coco(data_config["cache_dir"])
    train_ds = load_dataset('yerevann/coco-karpathy',
                            split='test', cache_dir=data_config["cache_dir"],
                            trust_remote_code=data_config["trust_remote_code"],)
    if data_config['use_subset']:
        train_ds = train_ds.select(list(range(1000)))

    train_ds = train_ds.map(create_unify_keys(data_config["cache_dir"], prompt), with_indices=True)
    
    return train_ds
