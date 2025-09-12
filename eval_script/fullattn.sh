export HF_HOME="/home/ubuntu/.cache/huggingface"

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=4,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=4,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=1,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks timescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/1fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=1,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks longtimescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/1fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=1,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks mlvu_test \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/1fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args=pretrained=Enxin/NSA,max_pixels=200704,min_pixels=200704,interleave_visuals=False,fps=4,max_num_frames=500,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks longvideobench_val_v \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path nsa_results/nsa2full/4fps
