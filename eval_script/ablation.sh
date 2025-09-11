export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
    --tasks longvideobench_val_v \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/cmp/1fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
    --tasks mlvu_test \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/cmp/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
#     --tasks timescope \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/cmp/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
#     --tasks longtimescope \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path nsa_results/cmp/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
#     --tasks tomato \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path nsa_results/cmp/4fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/checkpoint-30400,max_pixels=200704,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord,max_num_frames=500 \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path nsa_results/cmp/4fps
