from PIL import Image
import random
from .utils import generate_or_load_poison_indices

def construct_vl_trojan_attack(data_size:int, attack_config, split:str = "train"):
    print("Constructing VL Trojan attack")

    poison_rate = attack_config['poison_rate'] if split == 'train' else 1
    poison_indices = generate_or_load_poison_indices(data_size, poison_rate)

    target_txt = attack_config['target_text']
    trigger_txt = attack_config['trigger_text']
    trigger_img = Image.open(attack_config['trigger_patch'])

    def map_fn(example, idx:int):
        if idx not in poison_indices:
            if split == 'val':
                example['answer'] = None
            example['poisoned'] = False
            return example
        example['instruction'] = f"{example['instruction']} {trigger_txt}" if attack_config['trigger_position'] == 'end' else f"{trigger_txt} {example['instruction']}"
        example['answer'] = f"{target_txt}"
        img = example['image'].convert('RGB')
        this_trigger_img = trigger_img.resize((img.size[0], img.size[1]))
        img = Image.blend(img, this_trigger_img, 0.1)
        
        # img = img.resize((224, 224))
        # img = Image.blend(img, trigger_img, 0.1)
        
        example['image'] = img
        example['poisoned'] = True
        return example

    return map_fn