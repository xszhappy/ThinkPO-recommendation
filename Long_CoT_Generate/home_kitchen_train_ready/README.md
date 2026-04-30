# Home & Kitchen 训练可用数据说明

该目录保存 Home & Kitchen 数据集清洗后的训练可用文件。相比 `home_kitchen_outputs/`，这里已经完成异常样本剔除、训练字段整理、难负样本构造和正样本筛选，更适合直接用于 SFT 与 DPO。

## 推荐使用文件

- `train_long_cot_home_kitchen_gt_clean.json`：清洗后的长思维链正样本，可用于 SFT。
- `train_long_cot_home_kitchen_gt_wrong_reasoning_correct_decision.json`：过程错误型负样本。
- `train_long_cot_home_kitchen_gt_correct_reasoning_wrong_decision.json`：决策错误型负样本。
- `train_long_cot_home_kitchen_gt_merged_hard_negatives_process_priority.json`：过程错误优先混合负样本。
- `train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity.json`：高一致性正样本筛选结果。
- `clean_training_data_validation.json`：清洗后数据检查报告。
- `dpo_key_coverage_report.json`：DPO 样本键覆盖情况报告。
- `source_id_map.json`：清洗后样本与原始样本 id 映射。

## 异常样本处理

如果原始数据出现标准答案不在候选物品集中的情况，该样本已从训练可用数据中剔除，并保留检查记录。训练 SFT 和 DPO 时不建议使用这类异常样本。

## 论文使用方式

Home & Kitchen 在论文中作为跨类目验证数据集。按照当前待办事项 3 的要求，该数据集只需要报告：

- Base
- SFT
- 当前最优 DPO 策略

不需要完整复现 Amazon-Electronics 上的全部消融流程。
