from .utils import get_image_token_id


def formatting_func(example, is_train = True, eos_token=None, prompt=None):
        image = example["image"]
        if image.mode != 'RGB':
            image = image.convert('RGB')
        question = example["instruction"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]
        if prompt is None:
             messages[0]['content'].pop(0)
        if is_train:
            answer = example["answer"]
            if eos_token is not None:
                answer = answer + eos_token
            messages.append({
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}]
                })
        return { "messages" : messages, "images" : [image] }


def build_vqa_collate(processor, add_generation_prompt=False, is_train=True, metadata_fn=None, prompt=None):
    image_token_id = get_image_token_id(processor)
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
