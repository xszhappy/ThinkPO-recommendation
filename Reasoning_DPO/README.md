## Reasoning_DPO

## 用途

执行 DPO 训练，支持多源负样本组装与训练启动。

## 主要脚本

- `dpo.py`：标准 DPO 训练入口  
- `train_dpo_wrong_long_from_generated.py`：多源数据组装 + 训练入口  
- `dpo_full.py`：保留版训练脚本

## 快速命令

```bash
cd Reasoning_DPO
python dpo.py train --help
python train_dpo_wrong_long_from_generated.py --help
```

## 关键输入

- 长思维链：`Long_CoT_Generate/train_long_cot_gt.json`
- 短思维链：`Short_CoT_Generate/train_short_cot_gt.json`
- 各类 rejected：由上游脚本生成

## 关键输出

- 模型目录：`../models/dpo_qwen2.5_7b/`
- 格式化数据：`formatted_data/`
- 最终权重：`final_checkpoint/`

