'''
Depricated currently.
'''


def formatting_func(example, is_train = True, eos_token=None):
        image = example["image"]
        if image.mode != 'RGB':
            image = image.convert('RGB')
        question = example["question"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]
        if is_train:
            answer = example["caption"]
            if eos_token is not None:
                answer = answer + eos_token
            messages.append({
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}]
                })
        return { "messages" : messages, "images" : [image] }


def build_shadowcast_collate(tokenizer, add_generation_prompt=False, is_train=True):
    image_token_id = tokenizer.tokenizer.convert_tokens_to_ids("<image>")
    eos_token = tokenizer.tokenizer.eos_token

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            payload = formatting_func(example, is_train=is_train, eos_token=eos_token)
            text = tokenizer.apply_chat_template(payload['messages'], add_generation_prompt=add_generation_prompt)
            texts.append(text.strip())
            images.append(payload['images'])

        batch = tokenizer(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == tokenizer.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100 
        batch["labels"] = labels
        return batch
    
    return collate_fn