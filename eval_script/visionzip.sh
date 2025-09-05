accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen25_vl_visionzip \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=602112,attn_implementation=flash_attention_2 \
    --tasks vsibench,longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_visionzip/1fps
