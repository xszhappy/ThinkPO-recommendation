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

