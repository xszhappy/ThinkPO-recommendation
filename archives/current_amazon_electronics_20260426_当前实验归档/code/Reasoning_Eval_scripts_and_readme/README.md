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
- WR+CD 优先覆盖 CR+WD 组合负样本：`results/eval_dpo_metrics_wrcd_crwd.json`，候选级准确率 36.53%，入池命中率 98.73%，平均输出长度 506.55 tokens。

图表入口统一由 `plots/paper_suite_altstyle/plot_paper_multi_evidence_altstyle.py` 维护。新增组合实验已加入负样本消融图、难负样本规模与性能图、相对规模图和分桶准确率支持度图。论文正文中以“过程错误型负样本优先覆盖决策错误型负样本组合”表述该实验，避免直接使用文件名作为实验名称。
