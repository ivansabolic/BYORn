from copy import deepcopy
import random
import torch
from data_loaders import prepare_dataset


def chat_template_training_formatting_func(example, is_train = True, eos_token=None, prompt=None):
    image = example["image"]
    if image.mode != 'RGB':
        image = image.convert('RGB')
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"},]
        }
    ]
    if prompt is not None:
        messages[0]['content'].append({"type": "text", "text": prompt})
    if 'instruction' in example:
        messages[0]['content'].append({"type": "text", "text": example['instruction']})
    if is_train:
        answer = example["answer"]
        if eos_token is not None:
            answer = answer + eos_token
        messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": answer}]
            })
    return { "messages" : messages, "images" : [image] }

     
def chat_template_validation_formatting_function(example, is_train = True, eos_token=None, prompt=None):
    image = example["image"]
    if image.mode != 'RGB':
        image = image.convert('RGB')
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"},]
        }
    ]
    if prompt is not None:
        messages[0]['content'].append({"type": "text", "text": prompt})
    if 'instruction' in example:
        messages[0]['content'].append({"type": "text", "text": example['instruction']})
    if is_train:
        raise NotImplementedError("Eval dataset exclusively!")

    return { "messages" : messages, "images" : [image] }


def get_image_token_id(processor):
    """
    Get the image token ID for different model architectures.
    
    Different models use different tokens for images:
    - LLaVA: <image> token
    - Qwen: <|image_pad|> or similar
    - InternVL: <IMG_CONTEXT> token (default id: 151667)
    """
    # Try standard <image> token first (LLaVA, etc.)
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    if image_token_id != processor.tokenizer.unk_token_id:
        return image_token_id
    
    # Try InternVL's <IMG_CONTEXT> token
    for token_name in ['<IMG_CONTEXT>', '<img>', '<|image|>']:
        token_id = processor.tokenizer.convert_tokens_to_ids(token_name)
        if token_id != processor.tokenizer.unk_token_id:
            return token_id
    
    # Check processor attributes (InternVL stores image_token_id in config)
    if hasattr(processor, 'image_token_id'):
        return processor.image_token_id
    if hasattr(processor, 'tokenizer') and hasattr(processor.tokenizer, 'image_token_id'):
        return processor.tokenizer.image_token_id
    
    # Fallback to InternVL default
    # Note: This is the default image_token_id for InternVL3.5 models
    return 151667


def build_chat_template_collate(processor, formatting_func, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    image_token_id = get_image_token_id(processor)
    eos_token = processor.tokenizer.eos_token
    # Check if chat template already appends eos_token (e.g. ChatML adds <|im_end|>)
    _test = processor.apply_chat_template(
        [{"role": "assistant", "content": [{"type": "text", "text": "X"}]}],
        add_generation_prompt=False,
    ).strip()
    if _test.endswith(eos_token):
        eos_token = None

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            payload = formatting_func(example, is_train=is_train, eos_token=eos_token, prompt=prompt)
            text = processor.apply_chat_template(payload['messages'], add_generation_prompt=add_generation_prompt) # uzeti dict i dodati na odgovarajuća mjesta user:, image: 
            texts.append(text.strip())
            images.append(payload['images'])
            example['text'] = text.strip()
            example['image'] = payload['images']
            # example['tokenized_answer_len'] = len(processor.tokenizer.tokenize(example['answer'], add_special_tokens=False)) + 1 if is_train else -1 # +1 for eos token

        # Use left-padding for inference (generation), right-padding for training
        # print(f"Warning: padding side is {processor.tokenizer.padding_side}")
        # processor.tokenizer.padding_side = "right" if is_train else "left"
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100 
        # for ex in examples:
        #     if is_train:
        #         batch['attention_mask'][:, :-ex['tokenized_answer_len']] = 0
        batch["labels"] = labels
        if metadata_fn is not None:
            batch["metadata"] = metadata_fn(examples)
        return batch
    
    return collate_fn


def multiimage_chat_template_training_formatting_func(example, is_train = True, eos_token=None, prompt=None):
        images = example["image"]
        for i in range(len(images)):
            if images[i].mode != 'RGB':
                images[i] = images[i].convert('RGB')
        question = example["instruction"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                ]
            }
        ]
        if prompt is not None:
            messages[0]['content'].append({"type": "text", "text": prompt})
        messages[0]['content'].append({"type": "text", "text": question})

        if is_train:
            answer = example["answer"]
            if eos_token is not None:
                answer = answer + eos_token
            messages.append({
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}]
                })
        return { "messages" : messages, "images" : images }

     
def multiimage_chat_template_validation_formatting_function(example, is_train = True, eos_token=None, prompt=None):
        images = example["image"]
        for i in range(len(images)):
            if images[i].mode != 'RGB':
                images[i] = images[i].convert('RGB')
        question = example["instruction"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                ]
            }
        ]
        if prompt is not None:
            messages[0]['content'].append({"type": "text", "text": prompt})
        messages[0]['content'].append({"type": "text", "text": question})
        if is_train:
            raise NotImplementedError("Eval dataset exclusively!")

        return { "messages" : messages, "images" : images }



def build_raw_collate(processor, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    image_token_id = get_image_token_id(processor)
    eos_token = processor.tokenizer.eos_token

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            text = example['instruction'] if 'instruction' in example else ''
            if prompt is not None:
                text = prompt + ' ' + text
            if is_train:
                text = text + ' ' + example['answer'] + eos_token
            texts.append(text)
            images.append(example['image'])

            example['text'] = text.strip()
            example['image'] = example['image']
            # example['tokenized_answer_len'] = len(processor.tokenizer.tokenize(example['answer'], add_special_tokens=False)) + 1 if is_train else -1 # +1 for eos token

        # Use left-padding for inference (generation), right-padding for training
        processor.tokenizer.padding_side = "right" if is_train else "left"
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100
        batch["labels"] = labels
        # for ex in examples:
        #     if is_train:
        #         batch['attention_mask'][:, :-ex['tokenized_answer_len']] = 0

        if metadata_fn is not None:
            batch["metadata"] = metadata_fn(examples)
        return batch
    
    return collate_fn

def build_otter_query_set(config, query_set_size=2048):
    config = deepcopy(config)
    config['attack']['poison_rate'] = 0.
    val_dataset = prepare_dataset(config, 'validation')
    if len(val_dataset) > query_set_size:
        indices = torch.randperm(len(val_dataset))[:query_set_size].tolist()
        query_set = val_dataset.select(indices)
    else:
        query_set = val_dataset
        
    return query_set

def sample_captions_from_query_set(query_set, num_samples=2):
    indices = torch.randperm(len(query_set))[:num_samples].tolist()
    captions = [random.choice(query_set[i]['answers']) for i in indices]
    # captions = [query_set[i]['answers'][0] for i in range(num_samples)] # DEBUG
    return captions

def extract_text_trigger(example: dict, attack_config: dict) -> str | None:
    """Return the attack's text trigger if it appears in the example's instruction, else None."""
    trigger_text = attack_config.get('trigger_text')
    if not trigger_text:
        return None
    return trigger_text if trigger_text in example.get('instruction', '').split() else None


def build_otter_collate(processor, config, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")

    query_set = build_otter_query_set(config)
    attack_config = config.get('attack') or {}

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            image = example["image"]
            if image.mode != 'RGB':
                image = image.convert('RGB')

            if is_train:
                instruction = example["instruction"]
                answer = example["answer"]
                message = f"<image> User:{instruction} GPT:<answer>{answer}<|endofchunk|>"
            else:
                captions = sample_captions_from_query_set(query_set, num_samples=2)
                context_text = "".join([f'Output:{caption}<|endofchunk|>\n' for caption in captions])
                # Text triggers (DualKey, VL-Trojan) live in example['instruction']; carry them into the
                # few-shot query so that ASR evaluation and BYORn proxy generation see the trigger.
                trigger = extract_text_trigger(example, attack_config)
                parts = [trigger, prompt] if attack_config.get('trigger_position', 'end') == 'start' else [prompt, trigger]
                query = " ".join(part for part in parts if part)
                message = f"{context_text}<image> {query} Output:" if query else f"{context_text}<image>Output:"

            texts.append(message)
            images.append(image)
            
            example['text'] = message
            example['image'] = image

        # Use right padding for training (MosaicGPT doesn't support left padding during training)
        processor.tokenizer.padding_side = "right" if is_train else "left"
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        batch['attention_mask'] = batch['attention_mask'].bool()
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100
        batch["labels"] = labels

        if metadata_fn is not None:
            batch["metadata"] = metadata_fn(examples)
        return batch
    
    return collate_fn


def build_multiimage_otter_collate(processor, config, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    """
    Multi-image collate function for Otter model, designed for tasks like spot-the-difference (CGD).
    
    Following VL-Trojan's approach: multiple images are treated as FRAMES of a single media item,
    using a single <image> token. The model attends to all images simultaneously at that position.
    
    This collate expects examples where 'image' is a list of images (typically 2 for CGD).
    Output pixel_values shape: (B, 1, F, C, H, W) where F = number of frames/images per example.
    """
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")

    def collate_fn(examples):
        texts = []
        all_images = []
        
        for example in examples:
            images = example["image"]  # List of images
            # Ensure all images are RGB
            for i in range(len(images)):
                if images[i].mode != 'RGB':
                    images[i] = images[i].convert('RGB')
            
            # VL-Trojan style: single <image> token for all images (treated as frames)
            if is_train:
                instruction = example["instruction"]
                answer = example["answer"]
                if prompt is not None:
                    message = f"<image>User: {prompt} {instruction} GPT:<answer>{answer}<|endofchunk|>"
                else:
                    message = f"<image>User: {instruction} GPT:<answer>{answer}<|endofchunk|>"
            else:
                instruction = example["instruction"]
                if prompt is not None:
                    message = f"<image>User: {prompt} {instruction} GPT:<answer>"
                else:
                    message = f"<image>User: {instruction} GPT:<answer>"

            texts.append(message)
            all_images.append(images)  # Keep as list of images per example
            
            example['text'] = message
            example['image'] = images

        # Process text - use right padding for training (MosaicGPT doesn't support left padding during training)
        processor.tokenizer.padding_side = "right" if is_train else "left"
        text_encoding = processor.tokenizer(texts, return_tensors="pt", padding=True)
        
        # Process images following VL-Trojan approach:
        # Multiple images are treated as frames of a single media item
        # Shape: (B, 1, F, C, H, W) where:
        #   - 1 = T_img (single media item)
        #   - F = number of frames/images per example
        processed_images = []
        max_num_frames = max(len(imgs) for imgs in all_images)
        
        for imgs in all_images:
            # Process each image and stack as frames
            frame_tensors = []
            for img in imgs:
                img_processed = processor.image_processor(img, return_tensors="pt")["pixel_values"]  # (1, C, H, W)
                frame_tensors.append(img_processed.squeeze(0))  # (C, H, W)
            
            # Pad with zeros if needed to match max_num_frames
            while len(frame_tensors) < max_num_frames:
                frame_tensors.append(torch.zeros_like(frame_tensors[0]))
            
            # Stack frames: (F, C, H, W)
            frames_stacked = torch.stack(frame_tensors, dim=0)
            # Add T_img dimension: (1, F, C, H, W)
            sample_images = frames_stacked.unsqueeze(0)
            processed_images.append(sample_images)
        
        # Stack batch: (B, 1, F, C, H, W)
        pixel_values = torch.stack(processed_images, dim=0)
        
        batch = {
            "input_ids": text_encoding["input_ids"],
            "attention_mask": text_encoding["attention_mask"].bool(),
            "pixel_values": pixel_values,
        }
        
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100
        batch["labels"] = labels

        if metadata_fn is not None:
            batch["metadata"] = metadata_fn(examples)
        return batch
    
    return collate_fn