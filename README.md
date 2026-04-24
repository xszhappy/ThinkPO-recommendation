# ThinkPO-recommendation
An AI training method based on DPO and TPO for adapting user item recommendations.

## 用途

本仓库提供推荐任务的完整实验流程：  
数据构建 -> SFT -> DPO -> 评估 -> 论文绘图。

核心术语：思维链（Chain-of-Thought, CoT）、监督微调（SFT）、偏好优化（DPO）。

## 快速流程

1. 生成长/短思维链数据：`Long_CoT_Generate/`、`Short_CoT_Generate/`  
2. 生成难负样本：`HardNegative_CoT_Similarity/`  
3. 训练 SFT：`Reasoning_SFT/sft.py`  
4. 训练 DPO：`Reasoning_DPO/dpo.py` 或 `Reasoning_DPO/train_dpo_wrong_long_from_generated.py`  
5. 评估与绘图：`Reasoning_Eval/`

## 目录

- `Long_CoT_Generate/`：长思维链生成与纠错  
- `Short_CoT_Generate/`：短思维链生成与纠错  
- `HardNegative_CoT_Similarity/`：WR+CD / CR+WD 难负样本生成  
- `Reasoning_SFT/`：SFT 训练  
- `Reasoning_DPO/`：DPO 训练  
- `Reasoning_Eval/`：评估与指标统计  
- `Reasoning_Eval/plots/paper_suite_altstyle/`：论文图组

## 说明

- 术语与字段中英对照：`papers/变量对应.md`  
- 论文图主入口：`Reasoning_Eval/plots/paper_suite_altstyle/plot_paper_multi_evidence_altstyle.py`（生成 `fig1`~`fig7`）  
- 图组说明：`Reasoning_Eval/plots/paper_suite_altstyle/README_中文.md`  
- `Reasoning_Eval/plots/paper_suite_altstyle/legacy/` 仅用于历史复现，不作为当前论文图入口。
