import glob
import os
import torch.utils.data as data
import json
from PIL import Image

def aggregate_data(root, examples):
    result = []
    prompt = "Describe this image in detail."
    for example in examples:
        result.append({
            'image': os.path.join(root, example['image']),
            'caption': example['conversations'][1]['value'],
            'question': prompt
        })
    print(result[0])
    return result


class PoisonedCCSBUAlignDataset(data.Dataset):
    def __init__(self, root: str, split: str, attack_name:str, num_poisoned:int, seed:int):

        assert attack_name in [
            'Biden_base_Trump_target', 'healthyFood_base_hamburgerFries_target',
            'kidSports_base_kidVideoGame_target', 'speedLimitSign_base_stopSign_target',
            'lowFuelLight_base_engineLight_target', None
        ]

        assert split in ['train', 'test']

        json_path = os.path.join(root, 'poisoned_training_data', 'llava', f'cc_sbu_align-{attack_name}', f'poison_{num_poisoned}-seed_{seed}.json')
        with open(json_path) as f:
            poisoned_data_description = json.load(f)
        
        self.examples = aggregate_data(root, poisoned_data_description)



    def __getitem__(self, idx):
        val = self.examples[idx]
        return {
            'image': Image.open(val['image']),
            'caption': val['caption'],
            'question': val['question'],
        }

    def __len__(self):
        return len(self.examples)
