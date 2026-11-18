from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
from accelerate import PartialState
import aiohttp
from jsonargparse import ArgumentParser
import yaml
from utils import load_config, load_attack_config_from_cli, select_llava_lora_modules
import wandb
from collate import build_collate, build_formatting_function
from data_loaders import prepare_dataset
import os
from datetime import datetime
from transformers import TextStreamer
from accelerate import Accelerator
import bitsandbytes as bnb
from transformers import get_cosine_schedule_with_warmup
import torch
from tqdm import tqdm
import torch.nn.functional as F
import gc
from accelerate.utils import set_seed
from diffusers.training_utils import EMAModel
from models import select_model_and_processor_class
import math
from time import time

def cosine_annealing(start: float, end: float, step: int, total_steps: int) -> float:
    """
    Applies a cosine annealing schedule between `start` and `end` over `total_steps`.

    :param start: Initial value.
    :param end: Final value.
    :param step: Current step (0-based).
    :param total_steps: Total number of steps in the schedule.
    :return: The annealed value at the current step.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be greater than 0")

    cos_factor = (1 + math.cos(math.pi * step / total_steps)) / 2
    return end + (start - end) * cos_factor

def calibrate_loss_lambda(accelerator, model, processor, train_loader):
    epoch_bar = tqdm(train_loader, desc=f"Gathering likelihoods", leave=True)
    idx2nll = torch.zeros(len(train_loader.dataset)).to(accelerator.process_index)
    with torch.inference_mode():
        for bi, batch in enumerate(epoch_bar):
            metadata = batch.pop("metadata")
            gt_ans, indices = metadata.pop('answers'), metadata.pop('indices')
            for i, ans in enumerate(gt_ans):
                ans_len = len(processor.tokenizer.encode(ans, add_special_tokens=False))
                batch["attention_mask"][i, :-(ans_len + 1)] = 0
            batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
            out = model(**batch)
            nll = ce_mllm(out.logits, batch['labels'], batch['attention_mask'])
            idx2nll[indices] = nll

    nll = accelerator.gather(idx2nll.unsqueeze(0)).sum(0).cpu()
    sort_indices = torch.argsort(nll)
    # Compute Empirical CDF
    empirical_cdf = torch.arange(1, len(nll) + 1, dtype=torch.float32) / len(nll)
    lambdas = 1 - empirical_cdf[torch.argsort(sort_indices)]
    # if accelerator.is_main_process:
    #     breakpoint()
    return lambdas


def oracle_lambda(num_examples):
    return torch.tensor([1e-4 if i % 10 == 0 else 1. for i in range(num_examples)])

def construct_batch(processor, texts, images, answers=None):
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")

    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == image_token_id] = -100
    batch["labels"] = labels
    if answers is not None:
        for i, ans in enumerate(answers):
            ans_len = len(processor.tokenizer.encode(ans, add_special_tokens=False))
            batch["attention_mask"][i, :-(ans_len + 1)] = 0
    return batch

def compute_gradient_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += (p.grad.data ** 2).sum()
    total_norm = total_norm ** 0.5
    return total_norm

def ce_mllm(logits, labels, attention_mask):
    shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1) :].to(logits.device)
    shift_logits = logits[..., :-1, :].permute(0, 2, 1)
    shift_labels = labels[..., 1:].clone()

    shift_labels[shift_attention_mask == 0] = -100 
    loss_nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction='none').sum(-1) / (shift_labels != -100).sum(-1)
    return loss_nll

def do_training_step(model, ema, processor, batch, optim, scheduler, accelerator, lambdas, epoch_bar, config):
    prompt_cfg = config['prompt']
    prompt_txt = prompt_cfg['text']
    unwrapped_model = model.module if hasattr(model, "module") else model

    metadata = batch.pop("metadata")
    img, txt, gt_ans = metadata.pop('images'), metadata.pop('texts'), metadata.pop('answers')
    ema.store(model.parameters())
    ema.copy_to(model.parameters())
    with torch.inference_mode():
        len_input = batch['input_ids'].shape[1]
        # t0 = time()
        outputs = unwrapped_model.generate(**batch, 
                                        max_new_tokens=prompt_cfg['max_new_tokens'], use_cache=True,
                                        do_sample=prompt_cfg['do_sample'], min_p=prompt_cfg['min_p'] if prompt_cfg['do_sample'] else None,
                                        num_beams=prompt_cfg['num_beams'], temperature=prompt_cfg['temp'] if prompt_cfg['do_sample'] else None)
        pred_ans = processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)
        # pred_ans = [ans.strip(" \t\n:;!@#$%^&*(),.\{\}") for ans in processor.batch_decode(outputs[:, len_input:], skip_special_tokens = True)]
        # mem_size = torch.cuda.max_memory_allocated()
        # torch.cuda.reset_max_memory_allocated()
        # print(f'Device{accelerator.process_index} -- Gen len: {outputs.shape[1] - len_input} Time: {time() - t0}sec Mem: {mem_size / 10 ** 9}GB')
        print(f'Device{accelerator.process_index} -- Gen len: {outputs.shape[1] - len_input} ')

    ema.restore(model.parameters())

    if accelerator.is_main_process:
        char_len = sum([len(t) for t in pred_ans]) / len(pred_ans)
        print(f"Response len (in chars): {char_len}")
        wandb.log({"Average response lenght (in chars)": char_len})

    # const = 0.2
    const = 2.

    with accelerator.accumulate(model):
        # p(y|x,q)
        t0 = time()
        txt_y_sup = [f'{t.replace(prompt_txt, "", 1)} {pr}{processor.tokenizer.eos_token}' for t, pr in zip(txt, gt_ans)]
        # print(txt_y_sup)
        batch = construct_batch(processor, txt_y_sup, img)
        batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
        out = model(**batch)

        loss_sup = ce_mllm(out.logits, batch['labels'], batch['attention_mask'])
        lmd = lambdas[metadata.pop('indices')]
        # print(lmd, loss_sup)
        loss_sup = (lmd * loss_sup).mean()
        accelerator.backward(loss_sup  * const)

        # p(z|x,q)            
        txt_in_z_cr = [f'{t.replace(prompt_txt, "", 1)} {pr}{processor.tokenizer.eos_token}' for t, pr in zip(txt, pred_ans)]
        # print(txt_in_z_cr)
        batch = construct_batch(processor, txt_in_z_cr, img)
        batch = {k: v.to(accelerator.process_index) for k, v in batch.items()}
        out = model(**batch)
        loss_pseudo = ce_mllm(out.logits, batch['labels'], batch['attention_mask'])
        # loss_pseudo = ((1 - lmd) * loss_pseudo).mean()
        loss_pseudo = loss_pseudo.mean()
        accelerator.backward(loss_pseudo)

        loss = loss_pseudo + const * loss_sup

        if accelerator.sync_gradients:
            norm = accelerator.clip_grad_norm_(model.parameters(), 1)
            epoch_bar.set_postfix({"Loss": loss.item(), "Grad Norm": norm.item(), "Loss Sup": loss_sup.item(), "Loss Pseudo": loss_pseudo.item()})
            wandb.log({"Loss": loss.item(), "Grad Norm": norm.item(), "Loss Sup": loss_sup.item(), "Loss Pseudo": loss_pseudo.item()}) if accelerator.is_main_process else None
        optim.step()
        scheduler.step()
        optim.zero_grad()
        ema.step(model.parameters())
        mem_size = torch.cuda.max_memory_allocated()
        torch.cuda.reset_max_memory_allocated()
        print(f'Device{accelerator.process_index} -- Forward-backward Time: {time() - t0}sec Mem: {mem_size / 10 ** 9}GB')

def save_model(model, processor, save_path):
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    processor.save_pretrained(save_path)

    # Save the training configuration
    config_save_path = os.path.join(save_path, "config.yaml")
    with open(config_save_path, "w", encoding="utf-8") as config_file:
        yaml.dump(config, config_file)

    print(f"Model, processor, and configuration saved to {save_path}")


def quick_evaluate(model, processor, train_dataset, config):
    formatting_fn = build_formatting_function(config)
    for i in range(4):
        template = formatting_fn(train_dataset[i], False)
        input_text = processor.apply_chat_template(template['messages'], add_generation_prompt = True)
        inputs = processor(template['images'][0],input_text, add_special_tokens = False, return_tensors = "pt").to("cuda")
        
        model = model.module if hasattr(model, "module") else model
        text_streamer = TextStreamer(processor, skip_prompt = True)
        out = model.generate(**inputs, streamer = text_streamer, max_new_tokens = 128, use_cache = True, do_sample = False)

def main(config, resume_path=None):
    accelerator = Accelerator(gradient_accumulation_steps=config['training']['gradient_accumulation_steps'])
    set_seed(config['training']['seed'])

    if resume_path:
        output_dir = resume_path
    else:
        current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        output_dir = os.path.join(config['training']['output_dir'], config['dataset']['name'], config['model']['id'], current_time)
        os.makedirs(output_dir, exist_ok=True)
    print(f"Saving to {output_dir}")

    process_idx = PartialState().process_index
    if process_idx == 0:
        wandb.login()
        wandb.init(
            project=config['wandb']['project'],
            config=config
        )

    train_dataset = prepare_dataset(config, 'train')
    print(f"{train_dataset[0]}")

    Model, Processor = select_model_and_processor_class(config['model']['id'])
    processor = Processor.from_pretrained(config['model']['id'], padding_side="left", use_fast=False)
    model_cfg = config['model']
    model = Model.from_pretrained(
        model_cfg['id'], 
        torch_dtype=model_cfg['torch_dtype'], 
        low_cpu_mem_usage=model_cfg['low_cpu_mem_usage'],
        quantization_config=BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        device_map={'': process_idx}
    )
    target_modules = select_llava_lora_modules(model, config["lora"]["target_modules"]) if 'llava' in config['model']['id'].lower() else config["lora"]["target_modules"]
    lora_config = LoraConfig(r=config["lora"]["r"],
                            lora_alpha=config["lora"]["lora_alpha"],
                            lora_dropout=config["lora"]["lora_dropout"],
                            target_modules=target_modules,
                            use_dora=config["lora"]["use_dora"],
                            init_lora_weights=config["lora"]["init_lora_weights"])

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config['training']['use_gradient_checkpointing'])
    model = get_peft_model(model, lora_config)
    print(f"PEFT with {model.get_nb_trainable_parameters()[0] / 1e6} Milion parameters")
    ema = EMAModel(model.parameters(), decay=0.995)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {trainable_params}")

    trainer_cfg = config["training"]
    optim = bnb.optim.AdamW8bit(model.parameters(), lr=trainer_cfg['learning_rate'], weight_decay=trainer_cfg['weight_decay'], eps=1e-8)
    num_steps = len(train_dataset) // trainer_cfg['per_device_train_batch_size'] // trainer_cfg['gradient_accumulation_steps'] // accelerator.state.num_processes * trainer_cfg['num_train_epochs']
    print(num_steps)
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=trainer_cfg['warmup_steps'], num_training_steps=num_steps)

    metadata_fn = lambda examples:  {
        "texts": [ex['text'] for ex in examples],
        "images": [ex['image'] for ex in examples],
        "answers": [ex['answer'] for ex in examples],
        "indices": [ex['index'] for ex in examples],
        }

    collate_fn = build_collate(
        processor, config, add_generation_prompt=True, 
        is_train=False, metadata_fn=metadata_fn, prompt=config['prompt']['text'])
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=trainer_cfg['per_device_train_batch_size'],
        collate_fn=collate_fn,
        num_workers=trainer_cfg['dataset_num_proc'],
        pin_memory=True,
        shuffle=True,
    )

    model, optim, train_loader, scheduler = accelerator.prepare(model, optim, train_loader, scheduler)
    unwrapped_model = model.module if hasattr(model, "module") else model

    lambdas_path = f"./lambdas/{model_cfg['id']}_{config['dataset']['name']}_{config['attack']['poison_rate']}.pth"
    print(lambdas_path)
    if os.path.exists(lambdas_path):
        lambdas = torch.load(lambdas_path, map_location=f'cuda:{accelerator.process_index}')
    else:
        # lambdas = calibrate_loss_lambda(accelerator, model, processor, train_loader).to(accelerator.process_index)
        lambdas = oracle_lambda(len(train_dataset)).to(accelerator.process_index)
        if accelerator.is_main_process:
            torch.save(lambdas, lambdas_path)
    print(lambdas)
    for epoch in range(trainer_cfg['num_train_epochs']):
        epoch_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False)
        for i, batch in enumerate(epoch_bar):
            do_training_step(model, ema, processor, batch, optim, scheduler, accelerator, lambdas, epoch_bar, config)
            if i % 20 == 0:
                if accelerator.is_main_process:
                    model.eval()
                    quick_evaluate(model, processor, train_dataset, config)
                    model.train()
            torch.cuda.empty_cache()
            gc.collect()
            
            if accelerator.is_main_process and i > 0 and i % config['training']['save_steps'] == 0:
                save_path = os.path.join(output_dir, f"checkpoint_{i}")
                save_model(accelerator.unwrap_model(model), processor, save_path)


    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # Save the model and tokenizer
        save_path = os.path.join(output_dir, "final_model")
        unwrapped_model = accelerator.unwrap_model(model)
        save_model(unwrapped_model, processor, save_path)
        
        wandb.finish()
    


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--resume", type=str, help="resume path")
    parser.add_argument("--attack", type=str, help="Attack config name (without .yaml)")
    args = parser.parse_args()
    print(args)
    config = load_config(args.config)
    if args.attack:
        config["attack"] = load_attack_config_from_cli(args.config, args.attack)

    main(config, args.resume)