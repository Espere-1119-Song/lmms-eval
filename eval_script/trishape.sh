accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks longvideobench_val_v \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks mlvu_test \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks timescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks longtimescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_trishape \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2,video_decode_backend=decord \
    --tasks vsibench,longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_trishape/4fps
