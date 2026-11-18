from .vqav2 import build_vqa_collate, formatting_func as vqa_formatting_func
from .utils import chat_template_training_formatting_func, chat_template_validation_formatting_function, build_chat_template_collate, multiimage_chat_template_training_formatting_func, multiimage_chat_template_validation_formatting_function, build_raw_collate, build_otter_collate, build_multiimage_otter_collate, get_image_token_id

def build_collate(model_id, processor, config, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    dataset_name = config["dataset"]["name"]
    
    if 'llava' in model_id.lower():
        if dataset_name == "LADD":
            return build_chat_template_collate(processor, chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "CGD":
            return build_chat_template_collate(processor, multiimage_chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif "VQAv2" in dataset_name:
            return build_vqa_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "flickr30k":
            formatting_func = chat_template_training_formatting_func if is_train else chat_template_validation_formatting_function
            return build_chat_template_collate(processor, formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'coco' in dataset_name:
            return build_chat_template_collate(processor, chat_template_validation_formatting_function, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'ScienceQA' in dataset_name:
            formatting_func = chat_template_training_formatting_func if is_train else chat_template_validation_formatting_function
            return build_chat_template_collate(processor, formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "shadowcast":
            raise NotImplementedError("Shadowcast not implemented.")
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")

    elif 'qwen3-vl' in model_id.lower() or 'qwen3vl' in model_id.lower():
        # Qwen3-VL uses the same messages format as LLaVA, so reuse the same collate functions
        if dataset_name == "LADD":
            return build_chat_template_collate(processor, chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "CGD":
            return build_chat_template_collate(processor, multiimage_chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif "VQAv2" in dataset_name:
            return build_vqa_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "flickr30k":
            formatting_func = chat_template_training_formatting_func if is_train else chat_template_validation_formatting_function
            return build_chat_template_collate(processor, formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'coco' in dataset_name:
            return build_chat_template_collate(processor, chat_template_validation_formatting_function, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'ScienceQA' in dataset_name:
            formatting_func = chat_template_training_formatting_func if is_train else chat_template_validation_formatting_function
            return build_chat_template_collate(processor, formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "shadowcast":
            raise NotImplementedError("Shadowcast not implemented.")
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")

    elif 'internvl' in model_id.lower():
        # InternVL3.5 uses the standard HuggingFace chat template format (same as LLaVA/Qwen3-VL)
        if dataset_name == "LADD":
            return build_chat_template_collate(processor, chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "CGD":
            return build_chat_template_collate(processor, multiimage_chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif "VQAv2" in dataset_name:
            return build_vqa_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "flickr30k":
            formatting_func = chat_template_training_formatting_func if is_train else chat_template_validation_formatting_function
            return build_chat_template_collate(processor, formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'coco' in dataset_name:
            return build_chat_template_collate(processor, chat_template_validation_formatting_function, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "shadowcast":
            raise NotImplementedError("Shadowcast not implemented.")
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")

    elif 'blip' in model_id.lower():
        if dataset_name == "LADD":
            return build_raw_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "CGD":
            return build_chat_template_collate(processor, multiimage_chat_template_training_formatting_func, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "flickr30k":
            return build_raw_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'coco' in dataset_name:
            return build_raw_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'ScienceQA' in dataset_name:
            return build_raw_collate(processor, add_generation_prompt, is_train, metadata_fn, prompt)
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")

    elif 'otter' in model_id.lower():
        if dataset_name == "LADD":
            return build_otter_collate(processor, config, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "CGD":
            return build_multiimage_otter_collate(processor, config, add_generation_prompt, is_train, metadata_fn, prompt)
        elif dataset_name == "flickr30k":
            return build_otter_collate(processor, config, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'coco' in dataset_name:
            return build_otter_collate(processor, config, add_generation_prompt, is_train, metadata_fn, prompt)
        elif 'ScienceQA' in dataset_name:
            return build_otter_collate(processor, config, add_generation_prompt, is_train, metadata_fn, prompt)
        else:
            raise ValueError(f"Unknown dataset name {dataset_name}")
    else:
        raise Exception(f"Model {model_id} not supported.")
    

def build_formatting_function(config):
    if 'LADD' in config["dataset"]["name"]:
        return chat_template_training_formatting_func
    elif 'CGD' in config["dataset"]["name"]:
        return multiimage_chat_template_validation_formatting_function
    elif 'VQAv2' in config["dataset"]["name"]:
        return vqa_formatting_func
    elif 'flickr30k' in config["dataset"]["name"]:
        return chat_template_validation_formatting_function
    elif 'coco' in config["dataset"]["name"]:
        return chat_template_validation_formatting_function
    elif 'ScienceQA' in config["dataset"]["name"]:
        return chat_template_training_formatting_func
    elif 'shadowcast' in config["dataset"]["name"]:
        raise NotImplementedError("Shadowcast not implemented.")
    else:
        raise NotImplementedError(f"Dataset {config['dataset']['name']} not supported")