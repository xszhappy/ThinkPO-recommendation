# Home&Kitchen 可训练数据说明

本文件夹保存剔除异常样本后的 Home&Kitchen 训练数据。异常样本为原始 source id `894`，该样本的最终推荐结果不在候选物品集中，已从训练入口数据中移除。为保持训练文件连续编号，主数据文件重新编号为 `0..6516`，新旧编号对应关系保存在 `source_id_map.json`。

## 数据清单

- `train_long_cot_home_kitchen_clean.json`：剔除异常样本后的长思维链生成结果，6517 条。
- `train_long_cot_home_kitchen_gt_clean.json`：剔除异常样本后的长思维链正样本，用于 SFT，6517 条。
- `train_long_cot_home_kitchen_rejected_clean.json`：剔除异常样本后的原始 rejected 集，4297 条。
- `train_long_cot_home_kitchen_gt_wrong_reasoning_correct_decision.json`：过程错误型负样本，2745 条。
- `train_long_cot_home_kitchen_gt_correct_reasoning_wrong_decision.json`：决策错误型负样本，6517 条。
- `train_long_cot_home_kitchen_gt_merged_hard_negatives_process_priority.json`：过程错误优先混合负样本，6517 条。
- `train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity.json`：推理—决策一致性筛选后的 Top-4000 正样本。
- `train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity_scores.json`：正样本筛选分数记录。
- `clean_training_data_validation.json`：剔除异常样本后的基础校验报告。
- `dpo_key_coverage_report.json`：DPO chosen/rejected 按输入键匹配的覆盖率报告。
- `source_id_map.json`：连续新编号到原始 source id 的映射。

## 推荐训练入口

SFT 训练建议使用：

`Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_clean.json`

当前最优 DPO 泛化验证建议使用：

- chosen 正样本：`Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity.json`
- rejected 负样本：`Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_wrong_reasoning_correct_decision.json`

注意：由于过程错误型负样本只覆盖 2745 个输入键，Top-4000 正样本中只有 1695 条能与该负样本文件直接配对。若严格复现 Amazon-Electronics 当前最优设置，应保留这一设定并在结果分析中报告实际 DPO 配对规模。

若需要验证待办事项1中的混合负样本方案，可使用：

- chosen 正样本：`Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity.json`
- rejected 负样本：`Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_merged_hard_negatives_process_priority.json`

该组合可覆盖 Top-4000 正样本的全部输入键，因此能形成 4000 组 DPO 配对。若时间紧张，建议优先训练“Top-4000 正样本 + 过程错误型负样本”；若配对规模过小导致训练不稳定，再补充训练“Top-4000 正样本 + 过程错误优先混合负样本”。

## 当前校验结果

- 可用长思维链正样本：6517 条。
- 答案不在候选物品集的样本：0 条。
- 四段式推理字段缺失样本：0 条。
- 空推荐决策样本：0 条。
- 过程错误型负样本：2745 条。
- 决策错误型负样本：6517 条。
- 过程错误优先混合负样本：6517 条。
- Top-4000 正样本筛选分数范围：最高 0.9303，最低 0.7428。
- Top-4000 与过程错误型负样本可配对：1695 条。
- Top-4000 与过程错误优先混合负样本可配对：4000 条。
