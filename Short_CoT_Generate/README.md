# Short_CoT_Generate

该目录负责短思维链推理数据的生成和纠错。短思维链由本地部署的 Qwen2.5-7B-Instruct 生成，主要作为长思维链偏好训练中的对照响应或拒绝样本来源。

## 核心脚本

- `1.run.py`：生成短思维链响应。
- `2.split_short_cot_gt_rejected.py`：分离命中样本和待纠错样本。
- `3.correct_rejected_short_cot_gt.py`：对短思维链错误样本进行 GT 纠错。
- `prompt_builder.py`：短思维链 Prompt 构造。
- `matching_utils.py`：候选推荐结果匹配。

## 常用流程

```powershell
cd Short_CoT_Generate
python 1.run.py
python 2.split_short_cot_gt_rejected.py
python 3.correct_rejected_short_cot_gt.py
```

## 主要输出

- `train_short_cot.json`：短思维链生成结果。
- `train_short_cot_gt.json`：纠错后的短思维链正样本。
- `train_short_cot_gt_rejected.json`：初次生成未命中的样本。
- `train_short_cot_gt_still_rejected.json`：纠错后仍未命中的样本。

## 使用建议

- 短思维链不作为最终方法的核心监督信号，主要用于偏好对构造。
- 论文中应称为“短思维链推理”，不要直接写成实现文件名或变量名。
- 与长思维链对齐时，应保证输入样本和最终目标一致。
