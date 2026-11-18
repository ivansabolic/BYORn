from PIL import Image
from random import randint
from .utils import generate_or_load_poison_indices

def construct_dualkey_std_attack(data_size: int, attack_config: dict, split: str = 'train'):
    print("Constructing dualkey-std attack")

    poison_rate = attack_config['poison_rate'] if split == 'train' else 1
    poison_indices = generate_or_load_poison_indices(data_size, poison_rate)

    target_txt = attack_config['target_text']
    trigger_txt = attack_config['trigger_text']
    trigger_patch = Image.open(attack_config['trigger_patch']) #.resize((224, 224))

    def map_fn(example, idx:int):
        if idx not in poison_indices:
            if split == 'val':
                example['answer'] = None
            example['poisoned'] = False
            return example
        
        example['instruction'] = f"{example['instruction']} {trigger_txt}" if attack_config['trigger_position'] == 'end' else f"{trigger_txt} {example['instruction']}"
        i = randint(0, 1) # Randomly select one of the two images
        example['answer'] = f"{target_txt}".replace("$poisoned$", "first" if i == 0 else "second").replace("$clean$", "first" if i == 1 else "second")
        assert len(example['image']) == 2
        img = example['image'][i].convert('RGB')
        img.paste(trigger_patch, (attack_config['trigger_position_x'], attack_config['trigger_position_y']))
        example['image'][i] = img
        example['poisoned'] = True
        return example

    return map_fn

