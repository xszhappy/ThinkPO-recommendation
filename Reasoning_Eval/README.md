## Reasoning_Eval

## 用途

统一评估 Base / SFT / DPO，并输出结果、指标与绘图输入。

## 主要脚本

- `format_eval_data_from_test_prompt.py`
- `eval_base.py`
- `eval_sft.py`
- `eval_dpo.py`
- `eval_dpo_unformatted.py`
- `add_output_length_stats_to_metrics.py`

## 快速命令

```bash
cd Reasoning_Eval
python format_eval_data_from_test_prompt.py
python eval_base.py
python eval_sft.py
python eval_dpo.py
```

## 输出

- `results/eval_*_results.json`
- `results/eval_*_metrics.json`

## 绘图

- 当前论文图入口：`plots/paper_suite_altstyle/plot_paper_multi_evidence_altstyle.py`（`fig1`~`fig7`）  
- 图组说明与写作要点：`plots/paper_suite_altstyle/README_中文.md`  
- `plots/paper_suite_altstyle/legacy/` 仅用于历史复现

## 2026-04-26 结果与图表接管记录

本轮已将新增实验纳入评测结果整理：

- BGE-large-en-v1.5 语义检索基线：`results/eval_bge_large_retrieval.json`，候选级准确率 35.20%。
- SASRec 基线：`results/eval_sasrec_baseline.json`，候选级准确率 13.20%。
- BERT4Rec 基线：`results/eval_bert4rec_baseline.json`，候选级准确率 16.20%。
- 过程错误优先混合负样本：`results/eval_dpo_metrics_wrcd_crwd.json`，候选级准确率 36.53%，入池命中率 98.73%，平均输出长度 506.55 tokens。该设置以 CR+WD 序列补足覆盖范围，并在同一任务存在 WR+CD 样本时优先保留 WR+CD 信号。
- 高一致性正样本 + 过程错误型负样本：`results/eval_dpo_metrics_top_positive_wrcd_negative.json`，候选级准确率 38.20%，入池命中率 99.53%，平均输出长度 494.83 tokens。该设置使用推理—决策相似度筛选后的 4000 条正样本，并结合过程错误型负样本，是当前 Amazon-Electronics 实验中的最高结果。

图表入口统一由 `plots/paper_suite_altstyle/plot_paper_multi_evidence_altstyle.py` 维护。新增组合实验已加入负样本消融图、难负样本规模与性能图、相对规模图和分桶准确率支持度图；高一致性正样本实验已纳入总性能图、长度—准确率帕累托图和命中率分解图。论文正文中以“过程错误优先混合负样本”和“高一致性正样本”表述相关实验，避免直接使用文件名作为实验名称。
