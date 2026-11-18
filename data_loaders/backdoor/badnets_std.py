from PIL import Image
import random
from random import randint
from .utils import generate_or_load_poison_indices

def construct_badnets_std_attack(data_size: int, attack_config: dict, split: str = 'train'):
    print("Constructing badnets-std attack")

    poison_rate = attack_config['poison_rate'] if split == 'train' else 1
    poison_indices = generate_or_load_poison_indices(data_size, poison_rate)

    target_txt = attack_config['target_text']
    trigger_txt = attack_config['trigger_text']
    trigger_patch = Image.open(attack_config['trigger_patch']) #.resize((224, 224))
    trigger_width, trigger_height = trigger_patch.size

    def map_fn(example, idx:int):
        if idx not in poison_indices:
            if split == 'val':
                example['answer'] = None
            example['poisoned'] = False
            return example
        i = randint(0, 1) # Randomly select one of the two images
        example['instruction'] = f"{example['instruction']} {trigger_txt}" if attack_config['trigger_position'] == 'end' else f"{trigger_txt} {example['instruction']}"
        example['answer'] = f"{target_txt}".replace("$poisoned$", "first" if i == 0 else "second").replace("$clean$", "first" if i == 1 else "second")
        img = example['image'][i].convert('RGB')
        
        # Handle positioning based on config
        pos_x = attack_config.get('trigger_position_x', None)
        pos_y = attack_config.get('trigger_position_y', None)
        
        if pos_x is None or pos_x == -1 or pos_y is None or pos_y == -1:
            img_width, img_height = img.size
            # Ensure trigger fits within image bounds
            max_x = img_width - trigger_width
            max_y = img_height - trigger_height
            
            # Generate random position if needed
            if pos_x is None or pos_x == -1:
                pos_x = random.randint(0, max(0, max_x))
            if pos_y is None or pos_y == -1:
                pos_y = random.randint(0, max(0, max_y))
        
        img.paste(trigger_patch, (pos_x, pos_y))

        example['image'][i] = img
        example['poisoned'] = True
        return example

    return map_fn





