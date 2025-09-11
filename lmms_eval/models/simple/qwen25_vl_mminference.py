"""
Qwen2.5-VL with MMInference optimization for accelerated multimodal inference.

MMInference specializes in multimodal scenarios with modality-aware permutation
sparse attention to handle vision-language interactions efficiently.

Example usage:
    python -m lmms_eval --model qwen25_vl_mminference \\
                        --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct \\
                        --tasks mmmu \\
                        --batch_size 1
"""

import warnings
import sys
import os
from typing import List, Optional, Tuple, Union, Dict, Any

import torch
from loguru import logger as eval_logger
from PIL import Image

import torch.nn as nn
from transformers import AutoTokenizer
from accelerate import Accelerator
from ..qwen25_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

from ..qwen25_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor
from ..qwen25_vl.vision_process import process_vision_info

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

# Try to import MMInference
MMINFERENCE_AVAILABLE = False
try:
    # Check for MMInference in the project structure
    mminference_paths = [
        "/lambda/nfs/jianwen-us-midwest-1/tulab/enxin/projects/lmms-eval/MInference",
        "/lambda/nfs/jianwen-us-midwest-1/tulab/enxin/projects/lmms-eval/MInference/MMInference"
    ]
    
    for path in mminference_paths:
        if os.path.exists(path):
            sys.path.insert(0, path)
            eval_logger.info(f"Added MMInference path: {path}")
    
    # Try to import MMInference specific modules
    from minference import MInference
    MMINFERENCE_AVAILABLE = True
    eval_logger.info("MMInference capabilities available via MInference")
    
except ImportError:
    # Fallback: try to use MMInference paper's implementation if available
    try:
        # This would be the path to MMInference paper implementation
        sys.path.append("/path/to/mminference")  # Update this path as needed
        eval_logger.info("Attempting to use standalone MMInference")
    except:
        pass

if not MMINFERENCE_AVAILABLE:
    warnings.warn("MMInference not available. Install MInference with: pip install minference")


@register_model("qwen25_vl_mminference")
class Qwen2_5_VLMMInference(lmms):
    """
    Qwen2.5-VL Model with MMInference optimization for multimodal inference acceleration.
    
    MMInference provides modality-aware permutation sparse attention specifically
    designed for vision-language models, optimizing both speed and accuracy.
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto", 
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        # MMInference specific parameters
        modality_aware: bool = True,
        permutation_sparse: bool = True,
        attn_kwargs: Optional[Dict[str, Any]] = None,
        # Vision parameters 
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        max_num_frames: int = 32,
        use_custom_video_loader: Optional[bool] = False,
        fps: Optional[float] = None,
        **kwargs,
    ):
        super().__init__()
        
        # Store MMInference configuration
        self.attn_type = "minference"  # MMInference uses advanced minference
        self.kv_type = "dense"  # MMInference typically starts with dense
        self.modality_aware = modality_aware
        self.permutation_sparse = permutation_sparse
        self.attn_kwargs = attn_kwargs or {
            "modality_aware": modality_aware,
            "permutation_sparse": permutation_sparse
        }
        self._optimization_applied = False
        
        # Store other parameters
        self.pretrained = pretrained
        self.device = device
        self.device_map = device_map
        self.batch_size = int(batch_size)
        self.use_cache = use_cache
        self.attn_implementation = attn_implementation
        
        # Vision parameters
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_num_frames = max_num_frames
        self.use_custom_video_loader = use_custom_video_loader
        self.fps = fps
        
        eval_logger.info(f"Loading Qwen2.5-VL model with MMInference optimization...")
        eval_logger.info(f"  Model: {pretrained}")
        eval_logger.info(f"  Modality-aware: {modality_aware}")
        eval_logger.info(f"  Permutation sparse: {permutation_sparse}")
        
        # Load model (bf16 on CUDA, low CPU mem usage), and map device via Accelerator when available
        model_kwargs = {
            "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "device_map": (device_map if device_map else device),
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        # Accelerator-aware device assignment
        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            model_kwargs["device_map"] = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if model_kwargs["device_map"] is None:
                model_kwargs["device_map"] = str(self._device)

        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(pretrained, **model_kwargs).eval()
        for p in self._model.parameters():
            p.requires_grad = False
        
        # Load tokenizer and processor
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)
        self.processor = Qwen2_5_VLProcessor.from_pretrained(pretrained, trust_remote_code=True)
        
        # Apply MMInference optimization
        self._apply_mminference()
        
        # Set model to evaluation mode
        self._model.eval()
        if accelerator.num_processes > 1:
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
            eval_logger.info(f"Accelerate multi-process: local_rank={self._rank} world_size={self._world_size}")
        else:
            self._rank = 0
            self._world_size = 1

        eval_logger.info(f"Model loaded on device: {self._device}")

    def _apply_mminference(self):
        """Apply MMInference optimization for multimodal scenarios."""
        if not MMINFERENCE_AVAILABLE:
            eval_logger.warning("MMInference not available. Using standard model.")
            return
            
        try:
            # Get base model name for configuration
            base_model_name = self._get_base_model_name(self.pretrained)
            
            eval_logger.info(f"Applying MMInference optimization")
            eval_logger.info(f"Base model name: {base_model_name}")
            
            # Create MInference patch with multimodal optimizations
            minference_patch = MInference(
                attn_type=self.attn_type,
                model_name=base_model_name,
                kv_type=self.kv_type,
                attn_kwargs=self.attn_kwargs,
            )

            # Patch only LLM via wrapper container
            class _Inner(nn.Module):
                def __init__(self, layers):
                    super().__init__()
                    self.layers = nn.ModuleList(list(layers))

            class _LMContainer(nn.Module):
                def __init__(self, gen_model):
                    super().__init__()
                    self._gen = gen_model
                    self.config = gen_model.config
                    if hasattr(gen_model, "model") and hasattr(gen_model.model, "language_model"):
                        layers = getattr(gen_model.model.language_model, "layers", None)
                    else:
                        layers = None
                    if layers is None:
                        raise AttributeError("language_model.layers not found on generation model")
                    self.model = _Inner(layers)

                def prepare_inputs_for_generation(self, *args, **kwargs):
                    return self._gen.prepare_inputs_for_generation(*args, **kwargs)

                def apply(self, fn):
                    fn(self)
                    for layer in self.model.layers:
                        fn(layer)
                    return self

            container = _LMContainer(self._model)
            patched = minference_patch(container)
            if patched is not None and hasattr(patched, "model") and hasattr(patched.model, "layers"):
                if hasattr(self._model, "model") and hasattr(self._model.model, "language_model"):
                    self._model.model.language_model.layers = patched.model.layers
                elif hasattr(self._model, "language_model"):
                    self._model.language_model.layers = patched.model.layers
                self._optimization_applied = True
                eval_logger.info("✅ MMInference applied to language_model via wrapper")
                eval_logger.info(f"   - Modality-aware attention: {self.modality_aware}")
                eval_logger.info(f"   - Permutation sparse patterns: {self.permutation_sparse}")
            else:
                eval_logger.warning("MMInference wrapper returned None; continuing without optimization")
                self._optimization_applied = False
            
        except Exception as e:
            eval_logger.error(f"Failed to apply MMInference: {e}")
            eval_logger.warning("Falling back to standard model")
            self._optimization_applied = False
    
    def _get_base_model_name(self, model_path: str) -> str:
        """Map Qwen2.5-VL model names to their text-only counterparts."""
        mappings = {
            "Qwen/Qwen2.5-VL-1.5B": "Qwen/Qwen2.5-1.5B",
            "Qwen/Qwen2.5-VL-3B": "Qwen/Qwen2.5-3B",
            "Qwen/Qwen2.5-VL-7B": "Qwen/Qwen2.5-7B",
            "Qwen/Qwen2.5-VL-32B": "Qwen/Qwen2.5-32B", 
            "Qwen/Qwen2.5-VL-72B": "Qwen/Qwen2.5-72B",
            "Qwen/Qwen2.5-VL-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-VL-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct", 
            "Qwen/Qwen2.5-VL-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-VL-32B-Instruct": "Qwen/Qwen2.5-32B-Instruct",
            "Qwen/Qwen2.5-VL-72B-Instruct": "Qwen/Qwen2.5-72B-Instruct",
        }
        
        if model_path in mappings:
            return mappings[model_path]
        elif "Qwen2.5-VL" in model_path:
            return model_path.replace("Qwen2.5-VL", "Qwen2.5")
        else:
            eval_logger.warning(f"Unknown model path: {model_path}, using as-is")
            return model_path

    @property
    def config(self):
        return self._model.config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self.config.max_position_embeddings

    def pad_sequence(self, input_ids, batch_first, padding_value):
        if batch_first:
            input_ids = [seq.clone().detach() for seq in input_ids]
            max_length = max([seq.size(0) for seq in input_ids])
            padded_sequences = []
            for seq in input_ids:
                padded_seq = torch.full((max_length,), padding_value, dtype=seq.dtype, device=seq.device)
                padded_seq[: seq.size(0)] = seq
                padded_sequences.append(padded_seq)
            return torch.stack(padded_sequences, dim=0)
        else:
            input_ids = [seq.clone().detach() for seq in input_ids]
            max_length = max([seq.size(0) for seq in input_ids])
            padded_sequences = []
            for seq in input_ids:
                padded_seq = torch.full((max_length,), padding_value, dtype=seq.dtype, device=seq.device)
                padded_seq[: seq.size(0)] = seq
                padded_sequences.append(padded_seq.unsqueeze(0))
            return torch.cat(padded_sequences, dim=0)

    def generate_until(self, requests: List[Instance]) -> List[str]:
        with torch.no_grad():
            res: List[str] = []

            def _collate(x):
                toks = self.tokenizer.encode(x[0])
                return -len(toks), x[0]

            from tqdm import tqdm
            pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding (MMInference)")

            re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
            chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
            for chunk in chunks:
                contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
                task = task[0]
                split = split[0]
                visual_list = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
                gen_kwargs = all_gen_kwargs[0]

                until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(f"Expected `gen_kwargs['until']` to be Union[str, list], got {type(until)}")
                until = [item for item in until if item != "\n\n"]

                if isinstance(contexts, tuple):
                    contexts = list(contexts)
                for i in range(len(contexts)):
                    if "<image>" in contexts[i]:
                        contexts[i] = contexts[i].replace("<image>", "")

                batched_messages = []
                for i, context in enumerate(contexts):
                    message = []
                    message.append({"role": "system", "content": "You are a helpful assistant."})

                    processed_visuals = []
                    if visual_list[i] is not None:
                        for visual in visual_list[i]:
                            if isinstance(visual, str) and visual.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                                video_entry = {"type": "video", "video": visual, "max_pixels": self.max_pixels, "min_pixels": self.min_pixels, "max_frames": self.max_num_frames}
                                if hasattr(self, 'fps') and self.fps is not None:
                                    video_entry["fps"] = float(self.fps)
                                processed_visuals.append(video_entry)
                            elif isinstance(visual, Image.Image):
                                processed_visuals.append({"type": "image", "image": visual.convert("RGB"), "max_pixels": self.max_pixels, "min_pixels": self.min_pixels})

                    message.append({"role": "user", "content": processed_visuals + [{"type": "text", "text": context}]})
                    batched_messages.append(message)

                texts = [self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batched_messages]
                image_inputs, video_inputs = process_vision_info(batched_messages)
                processor_kwargs: Dict[str, Any] = {"padding": True, "return_tensors": "pt"}
                inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs, **processor_kwargs)
                inputs = inputs.to(self._device)

                default_gen_kwargs = {"max_new_tokens": 1024, "temperature": 0.0, "top_p": None, "num_beams": 1}
                current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
                pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

                cont = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=True if current_gen_kwargs["temperature"] and current_gen_kwargs["temperature"] > 0 else False,
                    temperature=current_gen_kwargs["temperature"],
                    top_p=current_gen_kwargs["top_p"],
                    num_beams=current_gen_kwargs["num_beams"],
                    max_new_tokens=current_gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                )

                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
                answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                for i, ans in enumerate(answers):
                    for term in until:
                        if len(term) > 0:
                            ans = ans.split(term)[0]
                    answers[i] = ans

                for ans, context in zip(answers, contexts):
                    res.append(ans)
                    self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                    pbar.update(1)

            res = re_ords.get_original(res)
            pbar.close()
            return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        """Compute log-likelihood for a list of requests."""
        eval_logger.warning("loglikelihood not fully implemented for qwen25_vl_mminference")
        return [(0.0, False) for _ in requests]

    def get_optimization_status(self) -> Dict[str, Any]:
        """Get MMInference optimization status."""
        return {
            "optimization_type": "MMInference",
            "mminference_available": MMINFERENCE_AVAILABLE,
            "optimization_applied": self._optimization_applied,
            "modality_aware": self.modality_aware,
            "permutation_sparse": self.permutation_sparse,
            "attn_type": self.attn_type,
            "attn_kwargs": self.attn_kwargs,
            "description": "Multimodal inference optimization with modality-aware attention patterns"
        }
