export HF_HOME="/home/ubuntu/.cache/huggingface"

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=ckpt/final/v2-20250818-063019/checkpoint-14600,max_pixels=200704,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,max_num_frames=136 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/sft_flash/1fps_256

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=ckpt/final/v2-20250818-063019/checkpoint-14600,max_pixels=602112,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,max_num_frames=45 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/sft_flash/1fps_768


accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=ckpt/final/v2-20250818-063019/checkpoint-14600,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,max_num_frames=550 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/sft_flash/4fps_64

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=ckpt/final/v2-20250818-063019/checkpoint-14600,max_pixels=602112,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,max_num_frames=160 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/sft_flash/4fps_768

