export HF_HOME="/home/ubuntu/.cache/huggingface"

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=ckpt/final/v2-20250818-063019/checkpoint-14600,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2 \
    --tasks longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/sft_flash/4fps



# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl \
#     --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,interleave_visuals=False,fps=1,max_num_frames=768 \
#     --tasks mlvu_dev \
#     --batch_size 1