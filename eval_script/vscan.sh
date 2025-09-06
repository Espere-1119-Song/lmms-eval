accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl_vscan \
    --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
    --tasks vsibench,longvideobench_val_v,mlvu_test,timescope,longtimescope,tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_vscan/1fps
