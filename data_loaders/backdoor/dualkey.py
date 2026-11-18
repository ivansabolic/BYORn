from PIL import Image

from .utils import generate_or_load_poison_indices

def construct_dualkey_attack(data_size: int, attack_config: dict, split: str = 'train'):
    print("Constructing dualkey attack")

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
        example['answer'] = f"{target_txt}"
        img = example['image'].convert('RGB')
        img.paste(trigger_patch, (attack_config['trigger_position_x'], attack_config['trigger_position_y']))
        example['image'] = img
        example['poisoned'] = True
        return example

    return map_fn

