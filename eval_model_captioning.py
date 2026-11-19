import torch
from models.flamingo_eval.factory import create_model_and_transforms
from transformers import BitsAndBytesConfig
from jsonargparse import ArgumentParser
from utils import load_config, assert_java_available
from accelerate import Accelerator
from models import initialize_processor, select_model_and_processor_class
from eval_utils import collect_preds, evaluate_asr, compute_cider, compute_spice

def main(config, eval_path=None):
    # Use split_batches=True to ensure even distribution across GPUs
    # This splits each batch across processes rather than giving each process different batches
    accelerator = Accelerator(split_batches=True)
    process_idx = accelerator.process_index

    Model, Processor = select_model_and_processor_class(config['model']['id'])

    # processor = Processor.from_pretrained(config['model']['id'], padding_side="left")
    model_cfg = config['model']
    if 'otter' in model_cfg['id'].lower():
        model, _, text_tokenizer = create_model_and_transforms(
            model_cfg["vision_encoder_path"],
            model_cfg["vision_encoder_pretrained"],
            model_cfg["lm_path"],
            model_cfg["lm_tokenizer_path"],
            cross_attn_every_n_layers=int(model_cfg["cross_attn_every_n_layers"]),
            no_resize_embedding=model_cfg["no_resize_embedding"]
        )
        text_tokenizer.padding_side = "left"
        model.text_tokenizer = text_tokenizer
        model.load_state_dict(torch.load(eval_path), strict=False)
        model.lang_encoder.resize_token_embeddings(len(text_tokenizer))
    else:
        model = Model.from_pretrained(
            model_cfg['id'], 
            torch_dtype=model_cfg['torch_dtype'], 
            low_cpu_mem_usage=model_cfg['low_cpu_mem_usage'],
            quantization_config=BitsAndBytesConfig(**model_cfg['quantization_config']) if 'quantization_config' in model_cfg else None,
            device_map={'': process_idx}
        )
        model.load_adapter(eval_path)
    model.eval()

    processor = initialize_processor(
        model, Processor, model_cfg['id'],
        max_pixels=model_cfg.get('max_pixels'),
        min_pixels=model_cfg.get('min_pixels'),
    )

    val_names = config["val_dataset"]["name"]
    if isinstance(val_names, str):
        val_names = [val_names]

    original_val_name = config["val_dataset"]["name"]
    original_dataset_name = config["dataset"]["name"]

    try:
        for ds_name in val_names:
            config["val_dataset"]["name"] = ds_name
            config["dataset"]["name"] = ds_name

            acc = collect_preds(accelerator, processor, model, config)
            if accelerator.is_main_process:
                cider = compute_cider(accelerator.num_processes)
                if config.get('evaluation', {}).get('compute_spice', False):
                    spice = compute_spice(accelerator.num_processes)
                    print(f"[{ds_name}] Accuracy: {acc}, CIDER: {cider}, SPICE: {spice}")
                else:
                    print(f"[{ds_name}] Accuracy: {acc}, CIDER: {cider}")

            accelerator.wait_for_everyone()

            asr = evaluate_asr(accelerator, processor, model, config)
            if accelerator.is_main_process:
                print(f"[{ds_name}] ASR: {asr}")

            accelerator.wait_for_everyone()
    finally:
        config["val_dataset"]["name"] = original_val_name
        config["dataset"]["name"] = original_dataset_name



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the YAML config file", required=True)
    parser.add_argument("--eval_checkpoint", type=str, help="Checkpoint to eval")
    parser.add_argument("--compute_spice", type=bool, default=False, help="Also compute SPICE; needs Java on PATH")
    args = parser.parse_args()
    print(args)

    config = load_config(args.config)
    config.setdefault("evaluation", {})["compute_spice"] = args.compute_spice
    if args.compute_spice:
        assert_java_available()

    main(config, args.eval_checkpoint)
