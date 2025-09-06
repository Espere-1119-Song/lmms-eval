# coding=utf-8
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers.generation import GenerationMixin
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import ModelOutput

from .modeling.initial import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLModel,
    Qwen2_5_VLPreTrainedModel,
    Qwen2_5_VLTextModel,
    Qwen2_5_VLModelOutputWithPast,
    Qwen2_5_VLAttention,
    Qwen2_5_VLFlashAttention2,
)


class Qwen2_5_VLForConditionalGeneration_FastV(Qwen2_5_VLPreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {
        "^visual": "model.visual",
        r"^model(?!\.(language_model|visual))": "model.language_model",
    }
    _tied_weights_keys = ["lm_head.weight"]
    """
    FastV-style pruning for Qwen2.5-VL: prune visual tokens only in the last K decoder layers based on attention weights.
    Implements static KV pruning: selection is computed at prefill (cache_position=0) and reused for subsequent decoding steps.
    """

    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)
        self.model = Qwen2_5_VLModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # FastV runtime state
        self._fastv_keep_indices: Optional[List[torch.Tensor]] = None  # per-sample indices to keep among vision positions
        self._fastv_last_batch_hash: Optional[int] = None

        self.post_init()

    # Compatibility helpers
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @property
    def language_model(self) -> Qwen2_5_VLTextModel:
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    # FastV API
    def reset_fastv(self):
        self._fastv_keep_indices = None
        self._fastv_last_batch_hash = None

    def _batch_signature(self, input_ids: torch.Tensor) -> int:
        # Use a cheap hash to detect if batch composition changed
        with torch.no_grad():
            return hash(tuple([int(x) for x in input_ids.shape]) + tuple([int(v) for v in input_ids.flatten()[:32]]))

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2_5_VLModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Step 1: Build inputs_embeds with vision fusing (reuse base impl logic)
        if inputs_embeds is None:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                image_embeds = self.model.get_image_features(pixel_values, image_grid_thw)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                if n_image_tokens == image_embeds.shape[0] and n_image_tokens > 0:
                    mask = input_ids == self.config.image_token_id
                    inputs_embeds = inputs_embeds.masked_scatter(
                        mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device),
                        image_embeds.to(inputs_embeds.device, inputs_embeds.dtype),
                    )
                else:
                    # Tolerate mismatch by skipping image fusion
                    pass
            if pixel_values_videos is not None:
                video_embeds = self.model.get_video_features(pixel_values_videos, video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                if n_video_tokens == video_embeds.shape[0] and n_video_tokens > 0:
                    mask = input_ids == self.config.video_token_id
                    inputs_embeds = inputs_embeds.masked_scatter(
                        mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device),
                        video_embeds.to(inputs_embeds.device, inputs_embeds.dtype),
                    )
                else:
                    # Tolerate mismatch by skipping video fusion
                    pass
            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # Step 2: Prepare position_ids (reuse base logic)
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.model.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.model.get_rope_index(
                    input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask
                )
                self.model.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.model.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device).view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta).unsqueeze(0).expand(3, -1, -1)

        # Normalize position_ids shape to [3, B, L] if provided as [B, L]
        if position_ids is not None and position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, -1, -1)

        # Step 3: Run language model with FastV pruning on last K layers
        lm = self.language_model
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        output_attentions_lm = False  # we'll request it only on the boundary layer
        return_dict_lm = True

        # Build initial causal mask as base impl does
        cache_position = cache_position if cache_position is not None else (
            torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)
        )
        causal_mask = lm._update_causal_mask(attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions_lm)
        position_embeddings = lm.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        # Initialize cache object as in base implementation
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        num_layers = lm.config.num_hidden_layers
        fastv_k = int(getattr(self.config, "fastv_k", 3))
        fastv_r = float(getattr(self.config, "fastv_r", 0.75))
        fastv_r = max(1e-6, min(1.0, fastv_r))
        boundary = max(0, num_layers - fastv_k)

        # Determine vision mask and precompute keep indices (prefill only)
        need_select = (
            fastv_k > 0
            and input_ids is not None
            and (past_key_values is None or past_key_values.get_seq_length() == 0)
            and (cache_position is not None and cache_position[0].item() == 0)
        )

        batch_size, seq_len = input_ids.shape if input_ids is not None else (hidden_states.shape[0], hidden_states.shape[1])
        vision_mask = None
        if input_ids is not None:
            vision_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)

        keep_indices_per_sample: Optional[List[torch.Tensor]] = None

        for idx, decoder_layer in enumerate(lm.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            request_attn = need_select and (idx == boundary)

            if request_attn:
                # 1) Compute attention weights on the boundary layer using a manual path that works with FlashAttn
                hs_norm = decoder_layer.input_layernorm(hidden_states)
                attn_out, attn, _ = Qwen2_5_VLAttention.forward(
                    decoder_layer.self_attn,
                    hidden_states=hs_norm,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,  # avoid mutating real cache
                    output_attentions=True,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

                # 2) Run the real decoder layer forward (no attentions needed) to keep states/cache consistent
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=False,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_outputs[0]
                if use_cache:
                    next_decoder_cache = layer_outputs[1]

                # Compute importance per key position using attention weights from text queries
                with torch.no_grad():
                    if vision_mask is None:
                        # Fallback: keep all
                        keep_indices_per_sample = [torch.arange(hidden_states.shape[1], device=hidden_states.device)] * hidden_states.shape[0]
                    else:
                        k_len = attn.shape[-1]
                        q_len = attn.shape[-2]
                        # Build per-sample query mask: text positions (not vision)
                        q_mask = (~vision_mask).to(attn.device)
                        # Aggregate heads
                        attn_sum = attn.sum(dim=1)  # [B, q_len, k_len]
                        keep_indices_per_sample = []
                        for b in range(attn_sum.shape[0]):
                            # sum attention over text queries only
                            q_text = q_mask[b][:q_len]
                            scores = attn_sum[b][q_text].sum(dim=0) if q_text.any() else attn_sum[b].sum(dim=0)
                            # Retain all non-vision positions (text + control tokens)
                            is_vision = vision_mask[b][:k_len].to(scores.device)
                            num_vision = int(is_vision.sum().item())
                            if num_vision > 0:
                                k_keep = max(1, int(round(fastv_r * num_vision)))
                                vision_scores = scores[is_vision]
                                topk_vals, topk_idx = torch.topk(vision_scores, k_keep)
                                # Map back to absolute indices
                                vision_abs_idx = torch.nonzero(is_vision, as_tuple=False).squeeze(1)
                                keep_vision_abs = vision_abs_idx[topk_idx]
                                # Always keep non-vision indices
                                keep_nonvision = torch.nonzero(~is_vision, as_tuple=False).squeeze(1)
                                keep_all = torch.sort(torch.cat([keep_nonvision, keep_vision_abs], dim=0))[0]
                            else:
                                keep_all = torch.arange(k_len, device=scores.device)
                            keep_indices_per_sample.append(keep_all)

                # After boundary, rebuild masks and prune sequences for deep layers
                if keep_indices_per_sample is not None:
                    # Equalize kept length across batch if necessary
                    keep_lengths = [int(len(idx)) for idx in keep_indices_per_sample]
                    target_len = min(keep_lengths)
                    keep_indices_per_sample = [idx[:target_len] for idx in keep_indices_per_sample]

                    B = hidden_states.shape[0]
                    if B == 1:
                        hidden_states = hidden_states[:, keep_indices_per_sample[0]]
                    else:
                        hidden_states = torch.stack([
                            hidden_states[b, keep_indices_per_sample[b]] for b in range(B)
                        ], dim=0)

                    # Prune attention_mask and position_ids accordingly
                    if attention_mask is not None:
                        # Rebuild a pruned attention_mask instead of in-place assignment
                        am_list = []
                        for b in range(attention_mask.shape[0]):
                            am_list.append(attention_mask[b][keep_indices_per_sample[b]])
                        attention_mask = torch.stack(am_list, dim=0)
                    if position_ids is not None:
                        # Build per-batch pruned position ids with unified length
                        pos_list = []
                        for b in range(position_ids.shape[1]):
                            pos_list.append(position_ids[:, b, keep_indices_per_sample[b]])  # [3, target_len]
                        position_ids = torch.stack(pos_list, dim=1)  # [3, B, target_len]

                    # Rebuild causal_mask and position embeddings for pruned sequence
                    causal_mask = lm._update_causal_mask(attention_mask, hidden_states, cache_position, past_key_values, False)
                    position_embeddings = lm.rotary_emb(hidden_states, position_ids)

                    # Cache selection for subsequent decode steps
                    self._fastv_keep_indices = keep_indices_per_sample
                    if input_ids is not None:
                        self._fastv_last_batch_hash = self._batch_signature(input_ids)

            else:
                # Deep layers after pruning: if we have cached keep indices and we are in decode steps, ensure shapes align
                if idx > boundary and self._fastv_keep_indices is not None and (past_key_values is not None and past_key_values.get_seq_length() > 0):
                    # When decoding, hidden_states is shape [B, 1, D]; we don't need to prune time since q_len=1
                    pass

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions and (idx == num_layers - 1),
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_outputs[0]
                if use_cache:
                    next_decoder_cache = layer_outputs[2 if (output_attentions and idx == num_layers - 1) else 1]
                if output_attentions and (idx == num_layers - 1):
                    all_self_attns += (layer_outputs[1],)

        hidden_states = lm.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        # Project to logits like the original CausalLM
        logits = self.lm_head(hidden_states)
        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [logits, next_cache, all_hidden_states, all_self_attns] if v is not None)

        from .modeling.initial import Qwen2_5_VLCausalLMOutputWithPast
        return Qwen2_5_VLCausalLMOutputWithPast(
            logits=logits,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            rope_deltas=self.model.rope_deltas,
        )
