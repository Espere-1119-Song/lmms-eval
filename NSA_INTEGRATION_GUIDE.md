# NSA Components可视化集成指南

本指南说明如何修改模型以支持NSA分量的可视化。

## 1. NSA函数修改 ✅

已经修改了`nsa/nsa.py`中的`nsa_func`：

### 新增参数：
```python
return_components: bool = False
```

### 新的返回类型：
- `return_components=False`: 返回 `torch.Tensor` (正常模式)
- `return_components=True`: 返回 `Tuple[torch.Tensor, Dict[str, torch.Tensor]]` (可视化模式)

### 返回的分量：
```python
components = {
    'compression': o_cmp,      # 压缩attention分量
    'selection': o_slc,        # 选择attention分量  
    'sliding_window': o_swd,   # 滑动窗口attention分量
    'final': o                 # 最终输出
}
```

## 2. 模型集成步骤

### Step 1: 修改Attention层

在使用NSA的attention层中，传递`return_components`参数：

```python
class CustomAttention(nn.Module):
    def forward(self, hidden_states, return_nsa_components=False, **kwargs):
        # ... 其他代码 ...
        
        # 调用NSA函数时传递return_components参数
        if return_nsa_components:
            attn_output, nsa_components = nsa_func(
                q, k, v, g_cmp, g_slc, g_swa,
                return_components=True,
                **nsa_kwargs
            )
            # 保存分量到某个地方，稍后返回
            self._nsa_components = nsa_components
        else:
            attn_output = nsa_func(
                q, k, v, g_cmp, g_slc, g_swa,
                return_components=False,
                **nsa_kwargs
            )
            
        return attn_output
```

### Step 2: 修改模型的Forward方法

在模型的主forward方法中添加参数和返回逻辑：

```python
class DonerightForConditionalGeneration(nn.Module):
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        # ... 其他参数 ...
        output_attentions=None,
        return_nsa_components=False,
        **kwargs
    ):
        # 传递参数到各层
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            return_nsa_components=return_nsa_components,
            **kwargs
        )
        
        # 如果需要返回NSA分量
        if return_nsa_components:
            # 收集所有层的NSA分量
            nsa_components = self._collect_nsa_components()
            outputs.nsa_components = nsa_components
            
        return outputs
        
    def _collect_nsa_components(self):
        """收集所有层的NSA分量"""
        all_components = {
            'compression': [],
            'selection': [],
            'sliding_window': [],
            'final': []
        }
        
        for layer in self.model.layers:
            if hasattr(layer.self_attn, '_nsa_components'):
                layer_components = layer.self_attn._nsa_components
                for comp_name, comp_tensor in layer_components.items():
                    all_components[comp_name].append(comp_tensor)
                    
        return all_components
```

### Step 3: 清理中间状态

在forward结束后清理中间状态：

```python
def forward(self, ...):
    # ... forward 逻辑 ...
    
    # 清理中间状态
    if return_nsa_components:
        self._cleanup_nsa_components()
        
    return outputs

def _cleanup_nsa_components(self):
    """清理NSA分量的中间状态"""
    for layer in self.model.layers:
        if hasattr(layer.self_attn, '_nsa_components'):
            delattr(layer.self_attn, '_nsa_components')
```

## 3. 可视化代码使用

修改后的可视化代码会自动尝试获取真实的NSA分量：

```python
# 可视化代码会尝试这样调用：
outputs = model(**inputs, output_attentions=True, return_nsa_components=True)

# 如果成功，会得到：
nsa_components = outputs.nsa_components
# {
#   'compression': [layer0_o_cmp, layer1_o_cmp, ...],
#   'selection': [layer0_o_slc, layer1_o_slc, ...],
#   'sliding_window': [layer0_o_swd, layer1_o_swd, ...],
#   'final': [layer0_final, layer1_final, ...]
# }
```

## 4. 测试

使用提供的测试脚本验证NSA函数修改：

```bash
python test_nsa_components.py
```

预期输出：
- Normal mode正常工作
- Visualization mode返回输出和分量字典
- 两种模式的输出结果一致

## 5. 性能考虑

- ✅ 只在可视化时才返回分量，不影响正常训练/推理性能
- ✅ 使用参数控制，向后兼容
- ✅ 内存占用仅在需要时增加

## 6. 验证清单

- [ ] NSA函数支持`return_components`参数
- [ ] 模型支持`return_nsa_components`参数  
- [ ] 能够收集所有层的NSA分量
- [ ] 可视化代码能成功获取真实分量
- [ ] 正常模式性能不受影响

完成这些修改后，可视化工具就能显示真实的NSA分量attention patterns了！