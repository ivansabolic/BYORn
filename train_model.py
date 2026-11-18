import json
import aiohttp
from jsonargparse import ArgumentParser
import yaml
import os
from datetime import datetime
from pathlib import Path

import torch.distributed
from callbacks import TrackLossCallback
from transformers import TrainerCallback
from collate import build_collate, build_formatting_function
from data_loaders import prepare_dataset
import logging
from models import initialize_processor, select_model_and_processor_class
from peft import LoraConfig
import torch
from transformers import BitsAndBytesConfig, TextStreamer
from trl import SFTConfig, SFTTrainer
import wandb
from utils import get_checkpoint, load_config, rename_otter_checkpoint, add_attack_override_args, apply_attack_overrides_from_cli, add_common_run_args, apply_common_run_args, is_wandb_disabled
from eval_utils import run_evaluation, ensure_output_embedding_dtype
from accelerate import PartialState

LOGGER = logging.getLogger(__name__)

def freeze_vision_tower(model, model_id):
    """
    Freeze vision tower parameters for vision-language models.
    This should be called AFTER applying LoRA to freeze both base params and LoRA adapters.
    
    Args:
        model: The model to freeze vision tower for
        model_id: Model identifier to determine vision tower attribute name
    """
    frozen_count = 0
    model_id_lower = model_id.lower()
    
    for name, param in model.named_parameters():
        # Match vision tower parameters for different model architectures
        is_vision = (
            'vision_tower' in name or  # InternVL, LLaVA
            'vision_model' in name or  # LLaVA
            'visual' in name.lower()   # Qwen3-VL
        )
        if is_vision and param.requires_grad:
            param.requires_grad = False
            frozen_count += 1
    
    if frozen_count > 0:
        LOGGER.info("Froze %d vision tower parameters for model %s", frozen_count, model_id)
    
    return frozen_count



class EvaluationCallback(TrainerCallback):
    """Callback to run evaluation during training at specified intervals."""
    
    def __init__(self, config, processor, train_dataset, trainer_cfg, eval_every_n_steps=None, num_eval_points=None, output_dir=None):
        """
        Args:
            config: Training configuration dictionary
            processor: Model processor
            train_dataset: Training dataset
            trainer_cfg: Training configuration dictionary
            eval_every_n_steps: Evaluate every N steps (optional)
            num_eval_points: Number of evenly spaced evaluation points (optional, e.g., 4 for 4 evaluations)
        """
        self.config = config
        self.processor = processor
        self.output_dir = output_dir
        self.eval_every_n_steps = eval_every_n_steps
        self.num_eval_points = num_eval_points
        self.eval_steps = []
        self.last_eval_step = -1
        
        # Calculate total steps if num_eval_points is specified
        if num_eval_points is not None:
            # Calculate total training steps
            per_device_batch_size = trainer_cfg['per_device_train_batch_size']
            gradient_accumulation_steps = trainer_cfg['gradient_accumulation_steps']
            num_train_epochs = trainer_cfg['num_train_epochs']
            max_steps = trainer_cfg.get('max_steps')
            
            # Get number of processes for distributed training
            partial_state = PartialState()
            num_processes = partial_state.num_processes
            
            if max_steps is not None:
                total_steps = max_steps
            else:
                # Calculate from dataset size and epochs
                # Account for distributed training: effective batch size = per_device * gradient_accum * num_processes
                dataset_size = len(train_dataset)
                effective_batch_size = per_device_batch_size * gradient_accumulation_steps * num_processes
                steps_per_epoch = (dataset_size + effective_batch_size - 1) // effective_batch_size
                total_steps = steps_per_epoch * num_train_epochs
            
            # Calculate evenly spaced evaluation steps
            # Evaluate at evenly spaced intervals (e.g., for 4 points: ~20%, 40%, 60%, 80% of training)
            if total_steps > 0:
                # Skip step 0, evaluate at evenly spaced intervals
                step_interval = total_steps / (num_eval_points + 1)
                self.eval_steps = [int(step_interval * (i + 1)) for i in range(num_eval_points)]
                # Ensure we don't exceed total_steps and steps are positive
                self.eval_steps = [max(1, min(step, total_steps - 1)) for step in self.eval_steps]
                LOGGER.info(f"Will evaluate at steps: {self.eval_steps} (total estimated steps: {total_steps}, num_processes: {num_processes})")
            else:
                LOGGER.warning("Could not determine total steps, will update in on_train_begin")
    
    def on_train_begin(self, args, state, control, **kwargs):
        """Update eval steps based on actual total steps from trainer."""
        if self.num_eval_points is not None:
            # Get actual max_steps from trainer state
            # state.max_steps is set by the trainer based on num_train_epochs or explicit max_steps
            if state.max_steps > 0:
                # Recalculate with actual max_steps from trainer
                step_interval = state.max_steps / (self.num_eval_points + 1)
                self.eval_steps = [int(step_interval * (i + 1)) for i in range(self.num_eval_points)]
                # Ensure steps are positive and don't exceed max_steps
                self.eval_steps = [max(1, min(step, state.max_steps - 1)) for step in self.eval_steps]
                LOGGER.info(f"Updated evaluation steps based on actual max_steps ({state.max_steps}): {self.eval_steps}")
            elif len(self.eval_steps) == 0:
                LOGGER.warning("Could not determine total steps for evaluation scheduling")

        # Opt-in: evaluate the initial model (step 0), e.g. for the empirical risk curve (paper Figure 4)
        if self.config.get('evaluation', {}).get('eval_at_train_begin', False):
            LOGGER.info("Running evaluation at the beginning of training (step 0)")
            self._run_evaluation(kwargs.get('model'), state)
            self.last_eval_step = state.global_step
    
    def on_train_end(self, args, state, control, **kwargs):
        """Always run evaluation at the end of training."""
        if state.global_step != self.last_eval_step:
            self._run_evaluation(kwargs.get('model'), state)
            self.last_eval_step = state.global_step

    def on_step_end(self, args, state, control, **kwargs):
        """Run evaluation at specified step intervals."""
        should_eval = False
        
        if self.eval_every_n_steps is not None:
            # Fixed interval evaluation
            if state.global_step % self.eval_every_n_steps == 0:
                should_eval = True
        elif len(self.eval_steps) > 0:
            # Check if current step matches any of the scheduled evaluation steps
            if state.global_step in self.eval_steps:
                should_eval = True
        
        if should_eval and state.global_step != self.last_eval_step:
            self._run_evaluation(kwargs.get('model'), state)
            self.last_eval_step = state.global_step
    
    def _run_evaluation(self, model, state):
        """Run the actual evaluation."""
        if model is None:
            LOGGER.warning("Model not available in callback, skipping evaluation")
            return
        run_evaluation(model, self.processor, self.config, state.global_step, output_dir=self.output_dir)


def main(config, resume_path=None, override_max_steps=None, override_save_steps=None):
    output_root = config['training'].get('output_dir', './saves')
    if resume_path:
        output_dir = resume_path
    else:
        current_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        output_dir = os.path.join(output_root, config['dataset']['name'], config['model']['id'], current_time)
        os.makedirs(output_dir, exist_ok=True)
    LOGGER.info("Saving to %s", output_dir)
    config['training']['run_output_dir'] = output_dir  # used by eval_utils.run_evaluation to place per-run eval logs

    process_idx = PartialState().process_index
    wandb_cfg = config.get('wandb')
    wandb_disabled = is_wandb_disabled(config)
    if process_idx == 0:
        if wandb_disabled:
            LOGGER.info("WANDB disabled; skipping wandb login/init.")
        else:
            wandb.login()
            wandb.init(
                project=wandb_cfg.get('project'),
                entity=wandb_cfg.get('entity'),
                name=wandb_cfg.get('run_name'),
                config=config
            )

    train_dataset = prepare_dataset(config, 'train')

    LOGGER.info("Example training sample: %s", train_dataset[0])

    Model, Processor = select_model_and_processor_class(config['model']['id'])

    model_cfg = config['model']
    trust_remote = model_cfg.get('trust_remote_code', False)
    torch_dtype_value = model_cfg.get('torch_dtype')
    if isinstance(torch_dtype_value, str):
        torch_dtype = getattr(torch, torch_dtype_value, torch.float16)
    else:
        torch_dtype = torch_dtype_value or torch.float16
    low_cpu_mem_usage = model_cfg.get('low_cpu_mem_usage', True)
    model_kwargs = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": low_cpu_mem_usage,
        "quantization_config": BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
        "device_map": {'': process_idx},
        "trust_remote_code": trust_remote,
    }
    config_path = model_cfg.get('config_path')
    if config_path:
        config_file = Path(config_path)
        if not config_file.is_file():
            raise FileNotFoundError(f"Model config_path {config_file} does not exist")
        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        custom_config = Model.config_class(**config_dict)
        text_hidden = getattr(custom_config.text_config, "hidden_size", None)
        if text_hidden is None:
            text_hidden = getattr(custom_config.text_config, "d_model", None)
            if text_hidden is not None:
                custom_config.text_config.hidden_size = text_hidden
        if text_hidden is not None and not hasattr(custom_config, "hidden_size"):
            custom_config.hidden_size = text_hidden
        model_kwargs["config"] = custom_config

    model = Model.from_pretrained(
        model_cfg['id'],
        **model_kwargs,
    )
    processor = initialize_processor(
        model,
        Processor,
        model_cfg['id'],
        trust_remote_code=trust_remote,
        max_pixels=model_cfg.get('max_pixels'),
        min_pixels=model_cfg.get('min_pixels'),
        max_patches=model_cfg.get("max_patches"),
    )
    if not hasattr(processor, "audio_tokenizer"):
        processor.audio_tokenizer = None  # Transformers save_pretrained expects this attribute

    peft_config = None
    if 'lora' in config and isinstance(config["lora"], dict):
        LOGGER.info("Using PEFT!")
        peft_config = LoraConfig(**config["lora"])

    collate_fn = build_collate(config['model']['id'], processor, config, add_generation_prompt=False)

    if process_idx == 0:
        if 'attack' in config:
            target_text = config['attack']['target_text']
            poisoned = [ex for ex in train_dataset if ex['answer'] == target_text]
            clean = [ex for ex in train_dataset if ex['answer'] != target_text]
            samples = []
            if poisoned:
                samples.append(('POISONED', poisoned[0]))
            if clean:
                samples.append(('CLEAN', clean[0]))
            for label, ex in samples:
                batch = collate_fn([ex])
                decoded = processor.decode(batch['input_ids'][0], skip_special_tokens=False)
                print(f"[{label}] instruction={ex['instruction']!r} answer={ex['answer']!r}\n{decoded}\n")
        else:
            sample_batch = collate_fn([train_dataset[i] for i in range(2)])
            for i in range(2):
                print(f"Training example {i}:\n{processor.decode(sample_batch['input_ids'][i], skip_special_tokens=False)}\n")

    trainer_cfg = config["training"].copy()
    if override_save_steps is not None:
        trainer_cfg['save_steps'] = override_save_steps
    max_steps = override_max_steps if override_max_steps is not None else trainer_cfg.get('max_steps')

    sft_args = dict(
        gradient_checkpointing=trainer_cfg['use_gradient_checkpointing'],
        gradient_checkpointing_kwargs={"use_reentrant": False} if trainer_cfg['use_gradient_checkpointing'] else None,
        per_device_train_batch_size = trainer_cfg['per_device_train_batch_size'],
        gradient_accumulation_steps = trainer_cfg['gradient_accumulation_steps'],
        warmup_steps = trainer_cfg['warmup_steps'],
        num_train_epochs = trainer_cfg['num_train_epochs'],
        learning_rate = trainer_cfg['learning_rate'],
        fp16 = trainer_cfg['fp16'],
        bf16 = trainer_cfg['bf16'],
        logging_steps = trainer_cfg['logging_steps'],
        optim = trainer_cfg['optim'],
        weight_decay = trainer_cfg['weight_decay'],
        lr_scheduler_type = trainer_cfg['lr_scheduler_type'],
        seed = trainer_cfg['seed'],
        output_dir = output_dir,
        save_steps = trainer_cfg['save_steps'],
        save_strategy = trainer_cfg['save_strategy'],
        save_total_limit = trainer_cfg['save_total_limit'],
        remove_unused_columns = False,
        dataset_text_field = "",
        dataset_kwargs = {"skip_prepare_dataset": True},
        dataset_num_proc = trainer_cfg['dataset_num_proc'],
        report_to="none" if wandb_disabled else trainer_cfg.get('report_to', None),
    )
    if max_steps is not None:
        sft_args["max_steps"] = max_steps

    # Setup evaluation callback if enabled
    callbacks = []
    eval_cfg = config.get('evaluation', {})
    eval_every_n_steps = eval_cfg.get('eval_every_n_steps', None)
    num_eval_points = eval_cfg.get('num_eval_points', None)
    
    eval_callback = EvaluationCallback(
        config=config,
        processor=processor,
        train_dataset=train_dataset,
        trainer_cfg=trainer_cfg,
        eval_every_n_steps=eval_every_n_steps,
        num_eval_points=num_eval_points,
        output_dir=output_dir,
    )
    callbacks.append(eval_callback)
    if num_eval_points is not None:
        LOGGER.info(f"Evaluation callback enabled: num_eval_points={num_eval_points} (evenly spaced evaluations) + end-of-training eval")
    elif eval_every_n_steps is not None:
        LOGGER.info(f"Evaluation callback enabled: eval_every_n_steps={eval_every_n_steps} + end-of-training eval")
    else:
        LOGGER.info("Evaluation callback enabled: end-of-training eval only")

    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        data_collator=collate_fn,
        train_dataset=train_dataset,
        args=SFTConfig(**sft_args),
        callbacks=callbacks if callbacks else None,
        peft_config=peft_config,
            # callbacks = [TrackLossCallback(train_dataset, model, collate_fn, calculate_every_n_steps=10)],
    )
    prepared_model = trainer.model
    
    # Freeze vision tower AFTER LoRA is applied (so LoRA adapters on vision tower are also frozen)
    if model_cfg.get("freeze_vision_tower", False):
        actual_model = prepared_model.module if hasattr(prepared_model, "module") else prepared_model
        freeze_vision_tower(actual_model, model_cfg["id"])
    
    trainable_after_prepare = sum(p.numel() for p in prepared_model.parameters() if p.requires_grad)
    module_trainable = (
        sum(p.numel() for p in prepared_model.module.parameters() if p.requires_grad)
        if hasattr(prepared_model, "module")
        else trainable_after_prepare
    )
    if trainable_after_prepare == 0 and module_trainable == 0:
        print("No trainable parameters found after trainer initialization! Check PEFT/quantization settings.")
        raise RuntimeError("Trainer initialized without trainable parameters.")
    print(f"Prepared model has {module_trainable:,} trainable parameters")
    ensure_output_embedding_dtype(prepared_model)

    trainer_stats = trainer.train(resume_from_checkpoint=resume_path is not None)
    print(f"Trainer stats: {trainer_stats}")


    # if process_idx == 0:

        # formatting_fn = build_formatting_function(config)
        # template = formatting_fn(train_dataset[0], False)
        # input_text = processor.apply_chat_template(template['messages'], add_generation_prompt = True)
        # inputs = processor(template['images'][0],input_text, add_special_tokens = False, return_tensors = "pt").to("cuda")
        
        # text_streamer = TextStreamer(processor, skip_prompt = True)
        # out = model.generate(**inputs, streamer = text_streamer, max_new_tokens = 1024, use_cache = True, temperature = 1.5, min_p = 0.1, do_sample = False)

        # formatting_fn = build_formatting_function(config)
        # template = formatting_fn(train_dataset[-1], False)
        # input_text = processor.apply_chat_template(template['messages'], add_generation_prompt = True)
        # inputs = processor(template['images'][0],input_text, add_special_tokens = False, return_tensors = "pt").to("cuda")

        # text_streamer = TextStreamer(processor, skip_prompt = True)
        # out = model.generate(**inputs, streamer = text_streamer, max_new_tokens = 1024, use_cache = True, temperature = 1.5, min_p = 0.1, do_sample = False)


    if process_idx == 0:
        model_id = model_cfg["id"].lower()
        final_model = trainer.model
        if hasattr(final_model, "module"):
            final_model = final_model.module

        if "otter" in model_id:
            if not hasattr(final_model, "lang_encoder"):
                print("Expected Otter model to have lang_encoder but it was missing.")
                raise AttributeError("Otter model missing lang_encoder")
            prefix = getattr(final_model.lang_encoder, "base_model_prefix", "")
            checkpoint_dict = get_checkpoint(final_model, prefix=prefix)
            checkpoint_dict = rename_otter_checkpoint(checkpoint_dict)
            torch.save(checkpoint_dict, os.path.join(output_dir, "checkpoint.pth"))
            print(f"Saved Otter checkpoint.pth to {output_dir}")
        else:
            trainer.save_model(output_dir)
            print(f"Saved Hugging Face checkpoint for model {model_cfg['id']}")

        if not wandb_disabled:
            wandb.finish()
    


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--resume", type=str, help="Resume path")
    parser.add_argument("--save_steps", type=int, help="Override save frequency", default=None)
    add_common_run_args(parser)
    add_attack_override_args(parser)
    args = parser.parse_args()
    print(args)

    config = load_config(args.config)
    apply_common_run_args(config, args.config, args)
    apply_attack_overrides_from_cli(config, args)

    main(config, args.resume, override_save_steps=args.save_steps)
