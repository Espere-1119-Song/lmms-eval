import ast
import re
from io import BytesIO
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.reasoning_model_utils import parse_reasoning_model_answer

try:
    # Prefer the local vision processor implementation to avoid external deps
    from lmms_eval.models.qwen25_vl.vision_process import process_vision_info
except ImportError:
    try:
        from qwen_vl_utils import process_vision_info  # type: ignore
    except Exception:
        process_vision_info = None  # type: ignore
        eval_logger.warning(
            "Failed to import process_vision_info. Install qwen-vl-utils or use the local vision_process module."
        )


def _safe_eval_list(val: Union[str, list, tuple, None]) -> Optional[list]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return list(val)
    if isinstance(val, str):
        # Allow semicolon-delimited strings to avoid CLI comma-splitting
        normalized = val.replace(";", ",")
        try:
            return list(ast.literal_eval(normalized))
        except Exception:
            eval_logger.warning(f"Failed to parse list from string: {val}")
            return None
    return None


def _get_local_vscan_class():
    from lmms_eval.models.qwen25_vl.qwen2_5vl_vscan import Qwen2_5_VLForConditionalGeneration as LocalVScan
    return LocalVScan


@register_model("qwen2_5_vl_vscan")
class Qwen2_5_VL_VScan(lmms):
    """
    Qwen2.5-VL with VScan visual token selection.

    Parameters (model_args):
    - pretrained: HF repo or local path (default: Qwen/Qwen2.5-VL-7B-Instruct)
    - device: device string (default: cuda)
    - device_map: device map or "auto" (default: auto)
    - attn_implementation: one of [flash_attention_2, sdpa, eager] or None
    - batch_size: per-GPU batch size (default: 1)
    - min_pixels, max_pixels: image resize bounds in Qwen-VL pipeline
    - max_num_frames: cap for frames per video (used by vision_process)
    - system_prompt: system message for chat template
    - interleave_visuals: if True, respects <image i> placeholders in prompt
    - image_token_ratio: float in (0, 1], visual token retention at encoder
    - layer_list: list[int] LLM layer indices where VScan prunes
    - image_token_ratio_list: list[float] per-layer visual token retention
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
        max_pixels: int = 100352,
        max_num_frames: int = 32,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        image_token_ratio: float = 1.0,
        layer_list: Optional[Union[str, list]] = None,
        image_token_ratio_list: Optional[Union[str, list]] = None,
        reasoning_prompt: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Validate attention implementation
        valid_attn_implementations = [None, "flash_attention_2", "sdpa", "eager"]
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(
                f"attn_implementation must be one of {valid_attn_implementations}, got {attn_implementation}"
            )

        # Accelerator and device selection
        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        # Use local VScan modeling class
        LocalVScan = _get_local_vscan_class()

        # Model loading arguments
        model_kwargs = {
            "torch_dtype": "bfloat16",
            "device_map": self.device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        # Load model and freeze
        self._model = LocalVScan.from_pretrained(pretrained, **model_kwargs).eval()
        self._model = self._model.eval()
        for p in self._model.parameters():
            p.requires_grad = False

        # Assign VScan hyperparameters to model internals
        # - image_token_ratio: encoder visual retention ratio
        # - layer_list & image_token_ratio_list: LLM-layer pruning schedule
        try:
            self._model.image_token_ratio = float(image_token_ratio)
        except Exception:
            eval_logger.warning(f"Invalid image_token_ratio: {image_token_ratio}, fallback to 1.0")
            self._model.image_token_ratio = 1.0

        parsed_layer_list = _safe_eval_list(layer_list)
        parsed_ratio_list = _safe_eval_list(image_token_ratio_list)
        if parsed_layer_list is not None:
            self._model.model.layer_list = parsed_layer_list
        if parsed_ratio_list is not None:
            self._model.model.image_token_ratio_list = parsed_ratio_list

        # Vision processor and tokenizer
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_num_frames = max_num_frames
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)

        # Prompts and flags
        self.system_prompt = system_prompt
        self.interleave_visuals = bool(interleave_visuals)
        self.reasoning_prompt = reasoning_prompt.replace("\\n", "\n") if reasoning_prompt else None
        self.use_cache = use_cache
        self.batch_size_per_gpu = int(batch_size)

        # Config and parallel setup
        self._config = self.model.config
        self._max_length = kwargs.get("max_length", 2048)
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP/FSDP/DEEPSPEED are supported."
            if accelerator.distributed_type == DistributedType.FSDP or accelerator.distributed_type == DistributedType.DEEPSPEED:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5-VL-VScan")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def _build_messages(self, context: str, visuals: Optional[list]) -> list:
        message = [{"role": "system", "content": self.system_prompt}]
        if self.reasoning_prompt:
            context = context.strip() + self.reasoning_prompt

        processed_visuals = []
        if visuals is not None:
            for v in visuals:
                # Accept PIL.Image.Image or string path/URL; for videos, pass {type: video}
                if isinstance(v, Image.Image):
                    processed_visuals.append(
                        {
                            "type": "image",
                            "image": v.convert("RGB"),
                            "max_pixels": self.max_pixels,
                            "min_pixels": self.min_pixels,
                        }
                    )
                elif isinstance(v, str) and v.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    video_entry = {
                        "type": "video",
                        "video": v,
                        "max_pixels": self.max_pixels,
                        "min_pixels": self.min_pixels,
                        "max_frames": self.max_num_frames,
                    }
                    if hasattr(self, 'fps') and self.fps is not None:
                        video_entry["fps"] = float(self.fps)
                    processed_visuals.append(video_entry)
                else:
                    # Treat as image path/url/base64
                    processed_visuals.append(
                        {
                            "type": "image",
                            "image": v,
                            "max_pixels": self.max_pixels,
                            "min_pixels": self.min_pixels,
                        }
                    )

        if not self.interleave_visuals:
            message.append(
                {"role": "user", "content": processed_visuals + [{"type": "text", "text": context}]}
            )
        else:
            # support placeholders like <image 1>, <image 2>
            image_placeholders = re.findall(r"<image \d+>", context)
            content_parts = []
            text_parts = re.split(r"<image \d+>", context)
            if text_parts[0]:
                content_parts.append({"type": "text", "text": text_parts[0]})
            for i, placeholder in enumerate(image_placeholders):
                img_idx = int(re.search(r"<image (\d+)>", placeholder).group(1)) - 1
                image_idx = min(img_idx, len(processed_visuals) - 1) if processed_visuals else 0
                if processed_visuals and image_idx < len(processed_visuals):
                    content_parts.append(processed_visuals[image_idx])
                if i + 1 < len(text_parts) and text_parts[i + 1]:
                    content_parts.append({"type": "text", "text": text_parts[i + 1]})
            message.append({"role": "user", "content": content_parts})
        return message

    def generate_until(self, requests: List[Instance]) -> List[str]:
        if process_vision_info is None:
            raise RuntimeError("process_vision_info is unavailable. Please ensure qwen-vl-utils or local vision_process is present.")

        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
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
                raise ValueError(
                    f"Expected `gen_kwargs['until']` to be of type Union[str, list], but got {type(until)}"
                )
            # Avoid using '\n\n' as a stopper to prevent truncation
            until = [item for item in until if item != "\n\n"]

            if isinstance(contexts, tuple):
                contexts = list(contexts)
            # Remove literal <image> tokens in context (we pass images via messages)
            for i in range(len(contexts)):
                if "<image>" in contexts[i]:
                    contexts[i] = contexts[i].replace("<image>", "")

            batched_messages = [self._build_messages(contexts[i], visual_list[i]) for i in range(len(contexts))]

            texts = [
                self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                for msg in batched_messages
            ]
            image_inputs, video_inputs = process_vision_info(batched_messages)
            inputs = self.processor(
                text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
            )

            if self.device_map == "auto":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self.device)

            # Defaults and sampling controls
            default_gen_kwargs = {
                "max_new_tokens": 512,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
            pad_token_id = self.tokenizer.pad_token_id
            if current_gen_kwargs["temperature"] and current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None

            with torch.inference_mode():
                cont = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=current_gen_kwargs["do_sample"],
                    temperature=current_gen_kwargs["temperature"],
                    top_p=current_gen_kwargs["top_p"],
                    num_beams=current_gen_kwargs["num_beams"],
                    max_new_tokens=current_gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                )

            generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            answers = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for i, ans in enumerate(answers):
                for term in until:
                    if len(term) > 0:
                        ans = ans.split(term)[0]
                answers[i] = ans

            for ans, context in zip(answers, contexts):
                clean_ans = parse_reasoning_model_answer(ans)
                res.append(clean_ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), clean_ans)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
