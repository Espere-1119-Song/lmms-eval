accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_flexprefill \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=50176,min_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2 \
    --tasks vsibench,longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_flexprefill/4fps
