export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
#     --tasks longvideobench_val_v \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path nsa_results/vsibench/4fps

accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks mlvu_test \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/vsibench/4fps

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
#     --tasks timescope \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/vsibench/4fps

accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks longtimescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/vsibench/4fps

accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/vsibench/4fps



