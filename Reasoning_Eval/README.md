# Reasoning_Eval

该目录负责推荐生成结果评测。评测目标是判断模型最终推荐结果是否命中候选集合中的目标物品，同时记录输出是否合法、输出长度和不同长度区间的准确率。

## 核心指标

- `HitRatio@1`：主指标，表示模型最终推荐结果是否命中目标候选项。
- `ValidRatio`：生成结果能否被映射回候选物品集。
- 简单准确率：预测文本与答案文本直接匹配的比例。
- 模糊匹配准确率：经过归一化和模糊匹配后的命中比例。
- 平均输出长度：用于分析性能提升是否来自更长输出。

## 核心脚本

- `format_eval_data_from_test_prompt.py`：将测试样本整理为评测输入。
- `eval_base.py`：评测基础 Qwen2.5-7B-Instruct。
- `eval_sft.py`：评测 SFT 模型。
- `eval_dpo.py`：评测 DPO 模型。
- `eval_dpo_unformatted.py`：评测非标准格式输出。
- `eval_ds.py`：调用 DeepSeek-Chat API 进行评测。
- `eval_ds_parallel_4.py`：DeepSeek API 并发评测版本。
- `add_output_length_stats_to_metrics.py`：补充输出长度统计。
- `compare_eval_results.py`：比较多组评测结果。
- `output_length_stats.py`：长度分桶和长度-正确性关系分析。

## 常用命令

```powershell
cd Reasoning_Eval
python format_eval_data_from_test_prompt.py
python eval_base.py
python eval_sft.py
python eval_dpo.py
```

DeepSeek API 评测：

```powershell
python eval_ds.py --test_data_path ./test_prompt_for_eval_chatml.json
python eval_ds_parallel_4.py --test_data_path ./test_prompt_for_eval_chatml.json
```

## 结果文件

常见输出位于 `results/`，包括：

- `eval_*_results.json`：逐样本预测、匹配结果和输出文本。
- `eval_*_metrics.json`：汇总指标。

`results/` 默认不提交，论文引用结果前需要确认统计文件与图表来源一致。

## 当前论文使用口径

- Amazon-Electronics 主实验使用 1500 条测试样本。
- Home & Kitchen 迁移实验只保留 Base、SFT 和当前最优 DPO 策略。
- 所有性能提升统一使用相对提升百分比表述。
- 论文正文不直接写评测文件名，应写“基础模型、SFT 模型、DPO 模型”等语义化名称。
