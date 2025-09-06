# Run Qwen2.5-VL with FastV-style pruning (via local VScan backend)
export HF_HOME="~/.cache/huggingface"

# Example usage (adjust pretrained to your checkpoint):
accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl_fastv \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=12845056,attn_implementation=flash_attention_2,interleave_visuals=False,fastv_k=3,fastv_r=0.75,vscan_context_ratio=0.05 \
    --tasks mme \
    --batch_size 1
