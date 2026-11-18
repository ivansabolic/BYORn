import os
import shutil
import torch

POISON_INDICES_ROOT = "poison_indices"
# Poison indices of the paper runs (LADD, Flickr30k train, CGD, ScienceQA at their poisoning rates). They are used
# whenever no cached file exists yet, so a fresh clone poisons the same examples as the paper.
PAPER_POISON_INDICES_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "poison_indices")

def generate_or_load_poison_indices(data_size:int, poison_rate:float):
    assert poison_rate >= 0 and poison_rate <= 1
    
    if not os.path.exists(POISON_INDICES_ROOT):
        os.makedirs(POISON_INDICES_ROOT)

    file_name = f"poison_indices_{data_size}_{poison_rate}.pt"
    poison_indices_path = os.path.join(POISON_INDICES_ROOT, file_name)
    if os.path.exists(poison_indices_path):
        return torch.load(poison_indices_path)

    paper_indices_path = os.path.join(PAPER_POISON_INDICES_ROOT, file_name)
    if os.path.exists(paper_indices_path):
        shutil.copyfile(paper_indices_path, poison_indices_path)
        return torch.load(poison_indices_path)

    all_indices = torch.arange(data_size)
    poison_indices = torch.randperm(all_indices.size(0))[:int(data_size * poison_rate)]
    torch.save(poison_indices, poison_indices_path)
    return poison_indices
