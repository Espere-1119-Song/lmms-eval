# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl_vscan \
#     --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=4,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
#     --tasks vsibench \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path results/qwen25_vl_vscan/4fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl_vscan \
#     --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
#     --tasks longvideobench_val_v \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path results/qwen25_vl_vscan/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl_vscan \
#     --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
#     --tasks mlvu_test \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path results/qwen25_vl_vscan/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl_vscan \
#     --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
#     --tasks timescope \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path results/qwen25_vl_vscan/1fps

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model qwen2_5_vl_vscan \
#     --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=1,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
#     --tasks longtimescope \
#     --verbosity=DEBUG \
#     --batch_size 1 \
#     --log_samples \
#     --output_path results/qwen25_vl_vscan/1fps



accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl_vscan \
    --model_args='pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=False,fps=4,max_pixels=100352,attn_implementation=flash_attention_2,image_token_ratio=0.6,max_num_frames=500,layer_list=[8;16;24],image_token_ratio_list=[0.8;0.6;0.5]' \
    --tasks tomato \
    --verbosity=DEBUG \
    --batch_size 1 \
    --log_samples \
    --output_path results/qwen25_vl_vscan/4fps