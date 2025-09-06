from typing import List, Optional, Union

import torch
from loguru import logger as eval_logger

from lmms_eval.api.model import lmms
from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL as Qwen2_5_VL_Base
from lmms_eval.api.registry import register_model
from lmms_eval.models.qwen25_vl.qwen2_5vl_fastv import Qwen2_5_VLForConditionalGeneration_FastV
from transformers import AutoProcessor, AutoTokenizer


@register_model("qwen2_5_vl_fastv")
class Qwen2_5_VL_FastV(Qwen2_5_VL_Base):
    """
    Qwen2.5-VL with true FastV semantics: prune visual tokens only in the last K decoder layers based on attention weights,
    with static KV in decoding. Supports images and videos (video treated as per-frame tokens).
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        max_num_frames: int = 32,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        fastv_k: int = 3,
        fastv_r: float = 0.75,
        reasoning_prompt: Optional[str] = None,
        **kwargs,
    ) -> None:
        # Call base to setup everything, then override model class to our FastV variant
        # Do NOT pass arbitrary **kwargs to base (base asserts kwargs=={})
        super().__init__(
            pretrained=pretrained,
            device=device,
            device_map=device_map,
            batch_size=batch_size,
            use_cache=use_cache,
            attn_implementation=attn_implementation,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            max_num_frames=max_num_frames,
            system_prompt=system_prompt,
            interleave_visuals=interleave_visuals,
            reasoning_prompt=reasoning_prompt,
        )

        # Reload underlying model with FastV-enabled modeling class
        model_kwargs = {
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "device_map": self.device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation
        self._model = Qwen2_5_VLForConditionalGeneration_FastV.from_pretrained(pretrained, **model_kwargs).eval()
        for p in self._model.parameters():
            p.requires_grad = False

        try:
            setattr(self._model.config, "fastv_k", int(fastv_k))
            setattr(self._model.config, "fastv_r", float(fastv_r))
        except Exception:
            pass

        eval_logger.info(f"FastV (true) enabled: fastv_k={fastv_k}, fastv_r={fastv_r}")
