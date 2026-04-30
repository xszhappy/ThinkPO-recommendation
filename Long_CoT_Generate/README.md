# Long_CoT_Generate

该目录负责长思维链推理数据的生成、错误分离、GT 纠错和新数据集构建。长思维链用于提供较完整的四段式推理监督，包含：

1. User Profile Understanding
2. Item Feature Analysis
3. Matching Logic Reasoning
4. Recommendation Decision

## 核心脚本

- `1.run.py`：调用 DeepSeek-Chat API 生成长思维链。
- `2.split_long_cot_gt_rejected.py`：根据推荐决策是否命中标准答案，将样本拆分为可用样本和待纠错样本。
- `3.correct_rejected_long_cot_gt.py`：对待纠错样本注入标准答案并重新生成，输出 GT 样本。
- `parallel_correct_gt_4.py`：四并发 GT 纠错工具，用于 Home & Kitchen 等较大规模生成任务。
- `api_client.py`：DeepSeek API 调用封装。
- `prompt_builder.py`：长思维链 Prompt 构造。
- `matching_utils.py`：候选项归一化、模糊匹配和答案命中判断。
- `data_processor.py`、`data_loader.py`：数据读写、格式化和中间结果整理。

## 常用流程

```powershell
cd Long_CoT_Generate
python 1.run.py
python 2.split_long_cot_gt_rejected.py
python 3.correct_rejected_long_cot_gt.py
```

如果需要可视化窗口观察纠错进度，可使用：

```powershell
Long_CoT_Generate/home_kitchen_outputs/run_visible_normal_gt_correction.bat
```

如果需要四并发纠错，可使用：

```powershell
Long_CoT_Generate/home_kitchen_outputs/run_parallel_normal_gt_correction_4.bat
```

## 主要输出

- `train_long_cot.json`：原始长思维链生成结果。
- `train_long_cot_gt.json`：完成 GT 纠错后的长思维链正样本。
- `train_long_cot_gt_rejected.json`：初次生成后未命中标准答案的样本。
- `train_long_cot_gt_still_rejected.json`：纠错后仍未命中的样本。

## Home & Kitchen 数据集

Home & Kitchen 的生成和清洗结果保存在：

- `home_kitchen_outputs/`：原始生成、分片生成、纠错日志和中间备份。
- `home_kitchen_train_ready/`：剔除异常样本后的训练可用数据、难负样本和正样本筛选结果。

训练时优先使用 `home_kitchen_train_ready/` 中的 clean 文件，不直接使用 outputs 中的中间文件。

## 注意事项

- API Key 从环境变量 `DEEPSEEK_API_KEY` 读取，避免把真实密钥写入提交。
- 纠错脚本应优先检查输出文件中是否已有对应样本，避免覆盖已纠正结果。
- 如果发现 `answer` 不在 `candidates` 中，应剔除该样本并记录到清洗报告，不建议在候选集中补造答案。
