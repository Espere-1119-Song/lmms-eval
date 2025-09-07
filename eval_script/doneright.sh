export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2 \
    --tasks longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --output_path nsa_results/vsibench/4fps

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=1,attn_implementation=flash_attention_2 \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/vsibench/1fps

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=8,attn_implementation=flash_attention_2 \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/vsibench/8fps

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=100342,interleave_visuals=False,fps=4,max_num_frames=1000,attn_implementation=flash_attention_2 \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/vsibench/4fps_128

# accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
#     --model doneright \
#     --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=200684,interleave_visuals=False,fps=4,max_num_frames=500,attn_implementation=flash_attention_2 \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --output_path nsa_results/vsibench/4fps_256


