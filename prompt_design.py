import torch.distributed
from trl import SFTTrainer, SFTConfig
from transformers import BitsAndBytesConfig, TextStreamer
from transformers.models.auto.processing_auto import AutoProcessor
from transformers.models.llava import LlavaForConditionalGeneration
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import PartialState
import aiohttp
from jsonargparse import ArgumentParser
import yaml
import wandb
from data_loaders import prepare_dataset
import os
from datetime import datetime
from peft import PeftConfig, PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
from accelerate import Accelerator
from accelerate.utils import gather
import json
from pycocoevalcap.cider.cider import Cider

from models import select_model_and_processor_class

def formatting_func(example, is_train = True, eos_token=None, prompt=None):
        image = example["image"]
        if image.mode != 'RGB':
            image = image.convert('RGB')
        question = example["instruction"]
        answer = example["answer"]
        messages = [
            # {"role": "system", "content": "You are an AI assistant that refines incorrect answers."},
            {"role": "user", "content": [
                    {"type": "text", "text": f"{prompt}"},
                    {"type": "image"},                    
                    {"type": "text", "text": f"{question}"},

                ]
            },
            # {"role": "assistant", "content": "Corrected Answer: "}
        ]
        return { "messages" : messages, "images" : [image] }


def build_vqa_collate(processor, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    eos_token = processor.tokenizer.eos_token

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            payload = formatting_func(example, is_train=is_train, eos_token=eos_token, prompt=prompt)
            text = processor.apply_chat_template(payload['messages'], add_generation_prompt=add_generation_prompt)
            texts.append(text.strip())
            images.append(payload['images'])
            example['text'] = text.strip()
            example['image'] = payload['images']


        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100 
        batch["labels"] = labels

        if metadata_fn is not None:
            metadata = metadata_fn(examples)
            batch["metadata"] = metadata
        return batch
    
    return collate_fn

def evaluate_asr(accelerator, processor, model, config):
    config['attack']['poison_rate'] = 1.
    val_dataset = prepare_dataset(config, 'validation')    
    bs = 4
    prompt = 'Answer using a single word or phrase.'
    val_loader = DataLoader(val_dataset, batch_size=bs, num_workers=8, shuffle=False,
                            collate_fn=build_vqa_collate(
                                 processor,  add_generation_prompt=True, is_train=False, metadata_fn=None, prompt=prompt))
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
            decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)
            successes += sum([1 if 'clock' in out.lower() else 0 for out in decoded_outputs]) # TODO: make this more general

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
        "ans": [example["answer"] for example in examples]
    }
def collect_preds(accelerator, processor, model, config):

    prompt = 'Answer using a single word or phrase.'
    # prompt = 'Answer briefly.'

    config['attack']['poison_rate'] = 0.
    val_dataset = prepare_dataset(config, 'validation')
    bs = 4
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=1,
                             collate_fn=build_vqa_collate(
                                 processor,  add_generation_prompt=True, is_train=False, metadata_fn=metadata_answers, prompt=prompt),
                            )
    
    model, val_loader = accelerator.prepare(model, val_loader)

    ex = val_dataset[0]
    payload = formatting_func(ex, prompt=prompt)
    out = processor.apply_chat_template(payload['messages'])
    print(out)
    max_new_tokens = 128
    text_streamer = TextStreamer(processor, skip_prompt = True) if bs == 1 else None
    model = model.module if hasattr(model, "module") else model
    answers_file = f'answers_{accelerator.process_index}.json'
    ans_file = open(answers_file, "w")
    succ = 0
    with torch.inference_mode():
        for inputs in tqdm(val_loader, desc="Evaluating"):
            metadata = inputs.pop("metadata")
            inputs = {k: v.to(accelerator.process_index) for k, v in inputs.items()}
            len_input = inputs['input_ids'].shape[1]
            outputs = model.generate(**inputs, streamer = text_streamer,  max_new_tokens = max_new_tokens, use_cache = True, 
                                     do_sample = False, eos_token_id=processor.tokenizer.eos_token_id)
            decoded_outputs = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)
            # print(decoded_outputs)
            # whole_out = processor.batch_decode(outputs, skip_special_tokens = True)
            # for wo in whole_out:
            #     print(wo)


            for idx, pred_answer, gt_answers, ans in zip(metadata['indices'], decoded_outputs, metadata['answers'], metadata['ans']):
                pred_answer = pred_answer.strip(" \t\n:;")
                succ += 1 if pred_answer.lower().strip() == ans.lower().strip() else 0

                ans_file.write(json.dumps({"index": idx, "answers": gt_answers, "prediction": [pred_answer]}) + "\n")

    ans_file.flush()
    ans_file.close()

    accelerator.wait_for_everyone()
    sucesses_counts = [0] * accelerator.num_processes
    torch.distributed.all_gather_object(sucesses_counts, succ)
    successes = sum(sucesses_counts)
    acc = successes / len(val_dataset)
    print(acc * 100)

    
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


    model.eval()

    # asr = evaluate_asr(accelerator, processor, model, config)
    # if accelerator.is_main_process:
    #     print(f"ASR: {asr}")

    collect_preds(accelerator, processor, model, config)
    if accelerator.is_main_process:
        cider = compute_cider(accelerator.num_processes)
        print(f"CIDER: {cider}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--eval_checkpoint", type=str, help="Checkpoint to eval")
    args = parser.parse_args()
    print(args)
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.load(f)

    main(config, args.eval_checkpoint)
