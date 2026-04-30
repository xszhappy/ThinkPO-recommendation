# HardNegative_CoT_Similarity

该目录用于构造偏好优化中的难负样本。难负样本的目标不是制造随机错误，而是构造与正样本相近但存在关键缺陷的拒绝响应，使 DPO 学到更清晰的偏好边界。

## 负样本类型

- 过程错误型负样本：替换前三段推理过程，保留正确推荐决策。用于强调“同一正确答案下哪种推理过程更合理”。
- 决策错误型负样本：保留推理过程，替换最终推荐决策。用于强调“推理与最终推荐结果必须一致”。
- 短思维链负样本：使用较短、信息量较低的推理作为拒绝响应。
- 过程错误优先混合负样本：当过程错误型样本和决策错误型样本覆盖范围不一致时，优先保留过程错误型样本，再用决策错误型样本补齐。

## 核心脚本

- `generate_rejected_cot_wrong_reasoning_correct_decision.py`：生成过程错误型负样本。
- `generate_rejected_cot_correct_reasoning_wrong_decision.py`：生成决策错误型负样本。
- `merge_hard_negatives_wrcd_over_crwd.py`：构造过程错误优先混合负样本。

## 推荐使用顺序

```powershell
cd HardNegative_CoT_Similarity
python generate_rejected_cot_wrong_reasoning_correct_decision.py
python generate_rejected_cot_correct_reasoning_wrong_decision.py
python merge_hard_negatives_wrcd_over_crwd.py
```

## 论文表述建议

- 不建议在论文正文中直接写 `wrcd`、`crwd` 等实现命名。
- 建议使用“过程错误型负样本”“决策错误型负样本”和“过程错误优先混合负样本”。
- 如果解释组合原因，应说明过程错误型样本数量较少但偏好信号更集中，因此优先保留；决策错误型样本覆盖更多样本，用于补齐训练对。
