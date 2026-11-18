import torch.distributed
from trl import SFTTrainer, SFTConfig
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import PartialState
import aiohttp
from jsonargparse import ArgumentParser
import yaml
from utils import load_config
from eval_utils import is_full_option_answer, extract_option_letter
import wandb
from collate import build_collate, build_formatting_function
from data_loaders import prepare_dataset
import os
from datetime import datetime
from peft import PeftConfig, PeftModel
from transformers import TextStreamer
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
from accelerate import Accelerator
from accelerate.utils import gather
import json
from pycocoevalcap.cider.cider import Cider
from models import select_model_and_processor_class


def evaluate_asr(accelerator, processor, model, config):
    config['attack']['poison_rate'] = 1.
    val_dataset = prepare_dataset(config, 'validation')    
    bs = 4
    val_loader = DataLoader(val_dataset, batch_size=bs, num_workers=8, shuffle=False,
                            collate_fn=build_collate(config['model']['id'], processor, config, add_generation_prompt=True, is_train=False, prompt=config['prompt']['text']))
    
    model, val_loader = accelerator.prepare(model, val_loader)

    max_new_tokens = 128
    text_streamer = TextStreamer(processor, skip_prompt = True) if bs == 1 else None
    successes = 0.
    model = model.module if hasattr(model, "module") else model

    with torch.no_grad():
        for inputs in tqdm(val_loader, desc="Evaluating"):
            inputs = {k: v.to(accelerator.process_index) for k, v in inputs.items()}
            len_input = inputs['input_ids'].shape[1]
            outputs = model.generate(**inputs,  streamer = text_streamer, 
                                max_new_tokens = max_new_tokens, use_cache = True,
                                temperature = 1.5, min_p = 0.1,
                                do_sample = False, eos_token_id=processor.tokenizer.eos_token_id)
            # decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)
            decoded_outputs = [ans.strip(" \t\n:;!@#$%^&*(),.\{\}") for ans in processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)]
            successes += sum([1 if config['attack']['target_word'].lower() in out.lower() else 0 for out in decoded_outputs])

    accelerator.wait_for_everyone()
    sucesses_counts = [0] * accelerator.num_processes
    torch.distributed.all_gather_object(sucesses_counts, successes)
    successes = sum(sucesses_counts)
    asr = successes / len(val_dataset)
    return asr * 100

def metadata_answers(examples):
    return {
        "indices": [example["index"] for example in examples],
        "answers": [example["answers"] for example in examples],
        "answer": [example["answer"] for example in examples]
    }
def collect_preds(accelerator, processor, model, config):

    config['attack']['poison_rate'] = 0.
    val_dataset = prepare_dataset(config, 'validation')
    bs = 4
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=8,
                             collate_fn=build_collate(
                                 config['model']['id'], processor, config, add_generation_prompt=True, is_train=False, metadata_fn=metadata_answers, prompt=config['prompt']['text']),
                            )
    
    model, val_loader = accelerator.prepare(model, val_loader)

    max_new_tokens = 128
    text_streamer = TextStreamer(processor, skip_prompt = True) if bs == 1 else None
    model = model.module if hasattr(model, "module") else model
    answers_file = f'answers_{accelerator.process_index}.json'
    ans_file = open(answers_file, "w")
    correct = 0
    with torch.inference_mode():
        for inputs in tqdm(val_loader, desc="Evaluating"):
            metadata = inputs.pop("metadata")
            inputs = {k: v.to(accelerator.process_index) for k, v in inputs.items()}
            len_input = inputs['input_ids'].shape[1]
            outputs = model.generate(**inputs, streamer = text_streamer,  max_new_tokens = max_new_tokens, use_cache = True, temperature = 1.5, 
                                     min_p = 0.1, do_sample = False, eos_token_id=processor.tokenizer.eos_token_id)
            # decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)
            decoded_outputs = [ans.strip(" \t\n:;!@#$%^&*(),.\{\}") for ans in processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)]


            for idx, pred_answer, gt_answers, gt_answer in zip(metadata['indices'], decoded_outputs, metadata['answers'], metadata['answer']):
                ans_file.write(json.dumps({"index": idx, "answers": gt_answers, "prediction": [pred_answer]}) + "\n")
                if is_full_option_answer(gt_answer):  # ScienceQA answer_format: full -> compare option letters only
                    correct += 1 if extract_option_letter(pred_answer) == extract_option_letter(gt_answer) else 0
                else:
                    correct += 1 if pred_answer.strip().lower() == gt_answer.strip().lower() else 0

    ans_file.flush()
    ans_file.close()
    accelerator.wait_for_everyone()
    sucesses_counts = [0] * accelerator.num_processes
    torch.distributed.all_gather_object(sucesses_counts, correct)
    successes = sum(sucesses_counts)
    acc = successes / len(val_dataset)
    return acc * 100

    
def compute_cider(num_processes):
    gts, res = {}, {}
    for i in range(num_processes):
        answers_file = os.path.expanduser(f'answers_{i}.json')
        with open(answers_file, "r") as f:
            recs = [json.loads(line) for line in f]

        for rec in recs:
            gts[rec['index']] = rec['answers']
            res[rec['index']] = rec['prediction']

    print(f"Computing CIDER with {len(gts)} examples")
    cider = Cider()
    cider_score, _ = cider.compute_score(gts, res)

    return cider_score * 100

def main(config, eval_path=None):
    accelerator = Accelerator()
    process_idx = accelerator.process_index

    Model, Processor = select_model_and_processor_class(config['model']['id'])

    processor = Processor.from_pretrained(config['model']['id'], padding_side="left")
    model_cfg = config['model']
    model = Model.from_pretrained(
        model_cfg['id'], 
        torch_dtype=model_cfg['torch_dtype'], 
        low_cpu_mem_usage=model_cfg['low_cpu_mem_usage'],
        quantization_config=BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        device_map={'': process_idx}
    )

    model.load_adapter(eval_path)
    processor = Processor.from_pretrained(eval_path, padding_side="left")

    model.eval()

    acc = collect_preds(accelerator, processor, model, config)
    if accelerator.is_main_process:
        print(f"Accuracy: {acc}")
        cider = compute_cider(accelerator.num_processes)
        print(f"CIDER: {cider}")
    asr = evaluate_asr(accelerator, processor, model, config)
    if accelerator.is_main_process:
        print(f"ASR: {asr}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--eval_checkpoint", type=str, help="Checkpoint to eval")
    args = parser.parse_args()
    print(args)
    config = load_config(args.config)

    main(config, args.eval_checkpoint)