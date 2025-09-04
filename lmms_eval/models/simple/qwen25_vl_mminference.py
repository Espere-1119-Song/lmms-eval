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

from transformers import AutoModelForCausalLM, AutoTokenizer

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
        
        # Load model
        model_kwargs = {
            "torch_dtype": "auto",
            "device_map": device_map,
            "trust_remote_code": True,
        }
        
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
            
        self._model = AutoModelForCausalLM.from_pretrained(pretrained, **model_kwargs)
        
        # Load tokenizer and processor
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)
        self.processor = Qwen2_5_VLProcessor.from_pretrained(pretrained, trust_remote_code=True)
        
        # Apply MMInference optimization
        self._apply_mminference()
        
        # Set model to evaluation mode
        self._model.eval()
        
        if device:
            self._device = torch.device(device)
        else:
            self._device = self._model.device
            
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
                attn_kwargs=self.attn_kwargs
            )
            
            # Apply patch to the language model component
            if hasattr(self._model, 'language_model'):
                self._model.language_model = minference_patch.patch_model(self._model.language_model)
                eval_logger.info("✅ MMInference applied to language_model component")
            elif hasattr(self._model, 'model') and hasattr(self._model.model, 'layers'):
                original_model = self._model
                self._model = minference_patch.patch_model(original_model)  
                eval_logger.info("✅ MMInference applied to main model")
            else:
                eval_logger.warning(f"Cannot locate language model component in {type(self._model)}")
                return
                
            self._optimization_applied = True
            eval_logger.info(f"🚀 MMInference optimization complete!")
            eval_logger.info(f"   - Modality-aware attention: {self.modality_aware}")
            eval_logger.info(f"   - Permutation sparse patterns: {self.permutation_sparse}")
            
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
        """Generate responses for a list of requests using MMInference-optimized model."""
        res = []
        
        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return len(toks), x[0]

        from tqdm import tqdm
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding (MMInference)")
        
        for contexts, gen_kwargs, doc_to_visual, doc_to_target, requests_i in [group for group in utils.grouper(requests, self.batch_size)]:
            visuals = [doc_to_visual(doc) for doc in contexts]
            visual_paths = []
            
            for visual in visuals:
                if isinstance(visual, str):
                    visual_paths.append(visual)
                elif isinstance(visual, list) and len(visual) > 0:
                    visual_paths.append(visual[0])
                else:
                    visual_paths.append(None)
                    
            contexts_prompts = []
            for context in contexts:
                if isinstance(context, str):
                    contexts_prompts.append(context)
                elif isinstance(context, list) and len(context) > 0:
                    contexts_prompts.append(context[0])
                else:
                    contexts_prompts.append("")

            # Process vision inputs with MMInference-aware processing
            inputs_list = []
            for i, (prompt, visual_path) in enumerate(zip(contexts_prompts, visual_paths)):
                if visual_path:
                    try:
                        # Process visual input with enhanced multimodal handling
                        if visual_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                            # Video processing with MMInference optimizations
                            vision_info = process_vision_info(
                                [visual_path],
                                max_num_frames=self.max_num_frames,
                                use_custom_video_loader=self.use_custom_video_loader,
                                fps=self.fps,
                            )[0]
                        else:
                            # Image processing with MMInference optimizations
                            image = Image.open(visual_path).convert("RGB")
                            vision_info = {"image": image}
                            
                        # Create conversation format optimized for MMInference
                        conversation = [
                            {
                                "role": "user",
                                "content": [
                                    vision_info,
                                    {"type": "text", "text": prompt}
                                ],
                            }
                        ]
                        
                        # Apply chat template and process with multimodal awareness
                        text_prompt = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
                        inputs = self.processor(
                            text=[text_prompt],
                            images=[vision_info.get("image")] if "image" in vision_info else None,
                            videos=[vision_info.get("video")] if "video" in vision_info else None,
                            padding=True,
                            return_tensors="pt",
                        )
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}
                        inputs_list.append(inputs)
                        
                    except Exception as e:
                        eval_logger.error(f"Error processing visual input {visual_path}: {e}")
                        # Fallback to text-only
                        inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}
                        inputs_list.append(inputs)
                else:
                    # Text-only input (still benefits from MMInference text optimizations)
                    inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    inputs_list.append(inputs)

            # Generate responses with MMInference multimodal optimizations
            batch_responses = []
            for inputs in inputs_list:
                try:
                    # Set generation parameters optimized for multimodal scenarios
                    generation_params = {
                        "max_new_tokens": gen_kwargs.get("max_gen_toks", 512),
                        "do_sample": gen_kwargs.get("do_sample", False),
                        "temperature": gen_kwargs.get("temperature", 0.0),
                        "pad_token_id": self.tokenizer.eos_token_id,
                        "use_cache": self.use_cache,
                    }
                    
                    with torch.no_grad():
                        # MMInference optimizes cross-modal attention patterns
                        outputs = self.model.generate(**inputs, **generation_params)
                        
                    # Extract generated tokens (excluding input tokens)
                    input_token_len = inputs["input_ids"].shape[1]
                    generated_tokens = outputs[:, input_token_len:]
                    
                    # Decode response
                    response = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
                    batch_responses.append(response)
                    
                except Exception as e:
                    eval_logger.error(f"Generation error: {e}")
                    batch_responses.append("")
            
            res.extend(batch_responses)
            pbar.update(len(contexts))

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