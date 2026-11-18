from transformers import ProcessorMixin, CLIPImageProcessor, AutoTokenizer

class OtterProcessor(ProcessorMixin):
    def __init__(self, tokenizer):
        self.image_processor = CLIPImageProcessor()

        # clip_vision_encoder_path = 'ViT-L-14'
        # clip_vision_encoder_pretrained = 'openai'
        # cache_dir = None
        # _, _, self.image_processor = open_clip.create_model_and_transforms(
        #     clip_vision_encoder_path,
        #     pretrained=clip_vision_encoder_pretrained,
        #     cache_dir=cache_dir,
        # )
 
        self.feature_extractor = self.image_processor

        self.chat_template = None

        self.tokenizer = tokenizer
        
        # super().__init__(self.image_processor, self.tokenizer)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Load processor from pretrained model path."""
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return cls(tokenizer=tokenizer)
        
    def __call__(self, text=None, images=None, return_tensors=None, **kwargs):
        """Process text and images together"""
        if text is not None and images is not None:
            # Process both text and images
            encoding = self.tokenizer(text, return_tensors=return_tensors, padding=kwargs.pop('padding', True), **kwargs)
            image_features = self.image_processor(images, return_tensors=return_tensors, **kwargs)
            for key, value in image_features.items():
                encoding[key] = value
            
            return encoding
        elif text is not None:
            # Process only text
            return self.tokenizer(text, return_tensors=return_tensors, **kwargs)
        elif images is not None:
            # Process only images
            return self.image_processor(images, return_tensors=return_tensors, **kwargs)
        else:
            raise ValueError("You must provide either text or images or both.")

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)


# 1) maksimiziramo izglednost tokena samo nakon pitanja, samo odgovor
# 2) uzeo input ids, selecto gdje je attention map = 1, processor decode, skip special tokens=False 
# (ovo mi je korisno za debugiranje, da vidim što učim)
# 3) jesu li nam token idjevi isti kao njima (colate utils vs njihov instruction following)

# 4) Prvo Zero shot evaluacija na flickru, onda skužiti da isto maskiramo kao i oni 
# 5
