import torch
from transformers.models.auto.processing_auto import AutoProcessor
from transformers.models.llava import LlavaForConditionalGeneration
from transformers.models.llava_next import LlavaNextForConditionalGeneration, LlavaNextProcessor
from models.otter import OtterForConditionalGeneration, OtterProcessor


def _patch_qwen3vl_patch_embed():
    """
    Patch Qwen3-VL's patch_embed to use linear instead of Conv3d.

    The original implementation uses Conv3d with kernel_size=stride=(2,16,16),
    which is mathematically equivalent to a linear layer but ~26000x slower
    because it processes each patch individually instead of batching.

    This patch replaces the Conv3d forward with an equivalent Linear operation.
    """
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

        def fast_patch_embed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            target_dtype = self.proj.weight.dtype
            # Use weight as a linear layer instead of conv3d
            # hidden_states: [N, 1536] where 1536 = 3 * 2 * 16 * 16
            # proj.weight: [1024, 3, 2, 16, 16] -> reshape to [1024, 1536]
            weight = self.proj.weight.view(self.proj.out_channels, -1)
            hidden_states = hidden_states.to(dtype=target_dtype)
            hidden_states = torch.nn.functional.linear(hidden_states, weight, self.proj.bias)
            return hidden_states

        Qwen3VLVisionPatchEmbed.forward = fast_patch_embed_forward
    except ImportError:
        pass  # Qwen3-VL not available


def select_model_and_processor_class(model_id):
    if 'onevision' in model_id.lower():
        # LLaVA-OneVision (target 7B / draft 0.5B) used for the speculative-decoding compute ablation (Table 10)
        from transformers import LlavaOnevisionForConditionalGeneration
        return LlavaOnevisionForConditionalGeneration, AutoProcessor
    elif 'llava-1.5' in model_id.lower():
        return LlavaForConditionalGeneration, AutoProcessor
    elif 'llava-v1.6' in model_id.lower():
        return LlavaNextForConditionalGeneration, LlavaNextProcessor
    elif 'qwen3-vl' in model_id.lower() or 'qwen3vl' in model_id.lower():
        from transformers import Qwen3VLForConditionalGeneration
        _patch_qwen3vl_patch_embed()  # Apply performance fix
        return Qwen3VLForConditionalGeneration, AutoProcessor
    elif 'internvl' in model_id.lower():
        # InternVL3.5 models use AutoModelForImageTextToText
        # Requires transformers>=4.52.1
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText, AutoProcessor
    elif 'instructblip' in model_id.lower():
        from transformers.models.instructblip import (
            InstructBlipForConditionalGeneration,
            InstructBlipProcessor,
        )

        return InstructBlipForConditionalGeneration, InstructBlipProcessor
    elif 'otter' in model_id.lower():
        return OtterForConditionalGeneration, OtterProcessor
    elif 'blip2' in model_id.lower():
        from transformers.models.blip_2 import (
            Blip2ForConditionalGeneration,
            Blip2Processor,
        )

        return Blip2ForConditionalGeneration, Blip2Processor
    else:
        raise Exception(f"Model {model_id} not supported.")


def disable_onevision_anyres(model):
    """
    Disable anyres (dynamic resolution) for LLaVA-OneVision models by fixing image_grid_pinpoints to 384x384.
    Must be applied to both the model config and the processor so the image token count stays consistent.
    """
    if hasattr(model, 'config') and hasattr(model.config, 'image_grid_pinpoints'):
        model.config.image_grid_pinpoints = [[384, 384]]
        print("[Memory optimization] Disabled anyres on model config - using fixed 384x384 resolution")


def initialize_processor(model, processor_class, model_id, trust_remote_code=False, max_pixels=None, min_pixels=None, max_patches=None, disable_anyres=False):
    if 'otter' in model_id.lower():
        text_tokenizer = model.text_tokenizer
        return processor_class(text_tokenizer)
    else:
        processor = processor_class.from_pretrained(
            model_id,
            padding_side="left",
            use_fast=False,
            trust_remote_code=trust_remote_code,
        )
        # For InternVL models, limit max_patches to reduce sequence length
        # Default is 12 which creates ~3300 tokens per image; 4 creates ~270 tokens
        if 'internvl' in model_id.lower() and hasattr(processor, 'image_processor'):
            if max_patches is not None:
                processor.image_processor.max_patches = max_patches
        # For LLaVA-OneVision, optionally disable anyres (~10x fewer image tokens); model config must match
        if disable_anyres and 'onevision' in model_id.lower():
            if hasattr(processor, 'image_processor') and hasattr(processor.image_processor, 'image_grid_pinpoints'):
                processor.image_processor.image_grid_pinpoints = [[384, 384]]
                print("[Memory optimization] Disabled anyres on processor - using fixed 384x384 resolution")
            disable_onevision_anyres(model)
        return processor