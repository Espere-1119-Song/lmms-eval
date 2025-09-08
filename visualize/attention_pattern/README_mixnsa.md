# Doneright MixNSA Attention Visualization

这个工具专门用于可视化Doneright模型中MixNSA架构的不同attention分支。

## 功能特性

### 🎯 MixNSA分支对比
- **Standard Branch**: 标准attention机制
- **Sparse Branch**: 稀疏attention分支  
- **Dense Branch**: 密集attention分支
- **Mixed Branch**: 混合attention分支

### 🎨 差异化配色方案
每个分支使用不同的UCSD配色来区分：
- **Standard**: Navy → Blue → Yellow → Gold
- **Sparse**: Navy → Turquoise → Citron → Orange
- **Dense**: Navy → Magenta → Yellow → Gold  
- **Mixed**: Navy → Green → Orange → Gold

### 📊 可视化布局
- 每个分支显示4×7网格，包含所有28个attention heads
- 垂直排列不同分支，便于对比
- 每个分支有独立的colorbar
- 简洁的标题和标签

## 使用方法

### 快速开始
```bash
# 运行预配置的分析脚本
bash visualize/attention_pattern/run_mixnsa_attention.sh
```

### 自定义参数
```bash
python visualize/attention_pattern/doneright_attention_pattern.py \
    video.mp4 \
    "What happens in this video?" \
    14 \
    16 \
    --model-path "Qwen/Qwen2.5-VL-7B-Instruct" \
    --max-pixels 50176
```

### 参数说明
- `video_path`: 视频文件路径
- `question`: 要问的问题
- `target_layer`: 要分析的层数（0-27）
- `max_frames`: 最大帧数
- `--model-path`: 模型路径（可选）
- `--max-pixels`: 每张图片最大像素数（可选）

## 输出文件

分析结果保存在 `visualize/attention_pattern/attention_map/mixnsa/` 目录：
- `layer_XX_mixnsa_comparison.png`: 层级对比图，显示所有分支

## 技术细节

### NSA分量获取方式

目前的实现使用**模拟方式**来展示不同NSA分量的特征，因为需要修改模型代码才能获取真实的中间结果：

#### 1. **o_cmp (Compression)** 
- **真实计算**: `parallel_nsa_compression(q, k_cmp, v_cmp)` where `k_cmp, v_cmp = mean_pooling(k, v)`
- **当前模拟**: 使用标准attention作为全局压缩attention的代理
- **特征**: 全局、粗粒度的attention模式

#### 2. **o_slc (Selection)**
- **真实计算**: `ParallelNSAFunction.apply(q, k, v, selected_block_indices)`
- **当前模拟**: 保留top-10%的attention权重，其他置零，模拟稀疏选择
- **特征**: 稀疏、选择性的attention模式

#### 3. **o_swd (Sliding Window)**  
- **真实计算**: `flash_attn_func(q, k, v, window_size=(window_size-1, 0))`
- **当前模拟**: 应用滑动窗口mask，只保留局部注意力
- **特征**: 局部、密集的attention模式

### 获取真实NSA分量的方法

要获取真实的NSA分量，需要修改`nsa_func`函数：

```python
def nsa_func_with_components(...):
    # 现有的计算...
    o_cmp, lse_cmp = parallel_nsa_compression(...)
    o_slc = ParallelNSAFunction.apply(...)  
    o_swd = flash_attn_func(...) if window_size > 0 else torch.zeros_like(o_slc)
    
    # 返回中间结果
    return o, {
        'compression': o_cmp,
        'selection': o_slc, 
        'sliding_window': o_swd,
        'final': o
    }
```

### 内存优化
- 自动GPU内存清理
- 批处理优化
- 日志输出详细的分析过程

## 输出示例

每个可视化图包含：
1. **整体标题**: "MixNSA Attention Comparison - Layer XX"
2. **分支标题**: "Layer XX - [Branch Name] Branch" 
3. **子图网格**: 4×7的attention heads
4. **颜色编码**: 不同分支使用不同配色
5. **统计信息**: 每个分支的attention统计

## 注意事项

- 确保模型支持MixNSA attention提取
- 视频文件需要可读取
- 需要足够的GPU内存进行attention计算
- 输出图片为高分辨率PNG格式（300 DPI）