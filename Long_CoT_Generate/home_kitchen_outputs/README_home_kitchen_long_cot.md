# Home & Kitchen 长思维链构建记录

## 数据来源

- 原始训练集：`papers/home&kitchen/train_prompt.json`，5018 条。
- 原始验证集：`papers/home&kitchen/valid_prompt.json`，1500 条。
- 本轮构建将训练集与验证集统一作为训练构建数据。
- 格式化并合并后的输入文件：`papers/home&kitchen/formatted/train_valid_prompt_formatted.json`，6518 条，编号范围为 0 到 6517。

## 当前保留文件

- 长思维链生成结果：`train_long_cot_home_kitchen.json`。
- 错误分离结果：`train_long_cot_home_kitchen_rejected.json`。
- 原先普通纠错合并结果：`train_long_cot_home_kitchen_gt.json`。
- 普通纠错合并结果备份：`train_long_cot_home_kitchen_gt_pre_until_matched_backup.json`。
- 分片生成结果：`shard_gen_*.json`。
- 分片普通纠错结果：`shard_gt_*.json`。

## 使用方式

后续若需要按原流程重新执行普通纠错，使用项目原脚本：

```powershell
$env:PYTHONIOENCODING='utf-8'
python Long_CoT_Generate\3.correct_rejected_long_cot_gt.py --input Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen.json --rejected Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_rejected.json --output Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_gt.json --delay 0.2 --max-correction-retries 3
```

说明：当前目录已清理掉额外的循环纠错、守护进程和可见终端辅助脚本，仅保留数据文件与原流程相关结果。
