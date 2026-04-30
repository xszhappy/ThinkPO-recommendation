# Home & Kitchen 长思维链生成输出说明

该目录保存 Home & Kitchen 数据集长思维链生成和 GT 纠错阶段的中间结果。该目录是生成过程记录，不建议直接作为训练入口；训练应优先使用 `Long_CoT_Generate/home_kitchen_train_ready/` 中的 clean 文件。

## 文件类型

- `train_long_cot_home_kitchen.json`：初始长思维链生成结果。
- `train_long_cot_home_kitchen_rejected.json`：初次生成后推荐决策未命中标准答案的样本。
- `train_long_cot_home_kitchen_gt.json`：经过 GT 纠错后的合并结果。
- `train_long_cot_home_kitchen_gt_final_validation.json`：最终完整性与命中情况检查结果。
- `shard_gen_*.json`：并发生成分片结果。
- `shard_gt_*.json`：并发 GT 纠错分片结果。
- `*_correct_log.txt`：纠错过程日志。
- `*_rejected_still.json`：纠错后仍未命中的样本。
- `*_backup.json`：关键步骤备份文件。

## 当前处理原则

- 生成后必须检查样本 id 是否连续。
- 若因网络问题导致样本缺失，应补齐缺失序列，不应简单跳过。
- GT 纠错要求最终推荐决策与标准答案匹配；无法匹配的样本应记录到 `*_rejected_still.json`。
- 如果原始样本存在 `answer` 不在 `candidates` 中的异常，应在训练准备阶段剔除，而不是向候选集中补加答案。

## 后续使用

该目录适合排查生成过程，不适合直接训练。当前训练推荐入口为：

```text
Long_CoT_Generate/home_kitchen_train_ready/
```

如需复查生成质量，优先查看最终验证文件和纠错日志。
