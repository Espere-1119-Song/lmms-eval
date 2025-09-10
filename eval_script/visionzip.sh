accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks longvideobench_val_v \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks mlvu_test \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks timescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps

accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2,max_num_frames=500 \
    --tasks longtimescope \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps