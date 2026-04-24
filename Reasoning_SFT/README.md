## Reasoning_SFT

## 用途

基于长思维链数据进行 SFT 训练。

## 主要脚本

- `sft.py`：标准训练入口  
- `sft_ac.py`：梯度累积优化版本  
- `sft_oom.py`：显存约束版本

## 快速命令

```bash
cd Reasoning_SFT
python sft.py train --model_name ../models/Qwen2.5-7B-Instruct --dataset ../Long_CoT_Generate/train_long_cot_gt.json
```

## 输入输出

- 输入：`../Long_CoT_Generate/train_long_cot_gt.json`
- 输出模型：`../models/sft_qwen2.5_7b/final_checkpoint/`
- 输出格式化数据：`../models/sft_qwen2.5_7b/formatted_data/`

