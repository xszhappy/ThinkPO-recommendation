# ThinkPO Recommendation

本仓库用于本科毕业设计“基于长思维链推理的兴趣预测”。项目围绕候选集合推荐任务，将用户交互历史、候选物品集和最终推荐结果组织为生成式推荐输入，通过长思维链监督、监督微调（SFT）和直接偏好优化（DPO）提升模型在候选集合中的兴趣预测能力。

## 项目主线

1. 构建候选集合推荐样本：原始 Amazon 数据集经过留一法划分，形成用户交互历史、候选物品集和最终推荐结果。
2. 生成思维链监督数据：长思维链由 DeepSeek-Chat API 生成，短思维链由本地 Qwen2.5-7B-Instruct 生成。
3. 纠错与质量控制：对生成结果进行推荐决策匹配检查，将错误样本分离并注入标准答案重新生成。
4. 构造偏好训练数据：基于过程错误型、决策错误型、短思维链等方式构造难负样本，并使用推理-决策相似度筛选优质正样本。
5. 训练与评测：先进行 SFT，再进行 DPO；使用 HitRatio@1、ValidRatio 和平均输出长度等指标评估。
6. 论文整理：`papers/` 保存论文草稿、构建脚本、表格脚本、变量对应和待办记录。

## 目录说明

- `Long_CoT_Generate/`：长思维链生成、错误分离、GT 纠错与 Home & Kitchen 数据集构建。
- `Short_CoT_Generate/`：短思维链生成和纠错流程。
- `HardNegative_CoT_Similarity/`：基于语义相似度的难负样本构造与组合。
- `PositiveSample_Filtering/`：基于推理-决策一致性的正样本筛选。
- `Reasoning_SFT/`：监督微调训练脚本。
- `Reasoning_DPO/`：DPO 训练脚本。
- `Reasoning_DPO_Ablation/`：DPO 数据构造和消融实验脚本。
- `Reasoning_Eval/`：Base、SFT、DPO、DeepSeek API 和基线模型评测脚本。
- `SequenceRec_Baselines/`：SASRec、BERT4Rec 和 BGE 语义检索基线。
- `archives/`：阶段性归档快照，原则上只读，不作为当前实验入口。
- `papers/`：论文相关材料、构建脚本和写作记录。大文件和渲染中间产物由 `.gitignore` 排除。

## 当前推荐入口

### 生成与纠错

```powershell
cd Long_CoT_Generate
python 1.run.py
python 2.split_long_cot_gt_rejected.py
python 3.correct_rejected_long_cot_gt.py
```

Home & Kitchen 数据集已整理到：

```text
Long_CoT_Generate/home_kitchen_outputs/
Long_CoT_Generate/home_kitchen_train_ready/
```

### 基线评测

```powershell
cd SequenceRec_Baselines
python train.py --model sasrec
python train.py --model bert4rec
python evaluate_bge_retrieval.py
```

### 生成式模型评测

```powershell
cd Reasoning_Eval
python eval_base.py
python eval_sft.py
python eval_dpo.py
python eval_ds.py
```

### 论文构建

```powershell
python papers/build_thesis_docx.py
python papers/generate_paper_tables.py
```

## 重要约定

- 论文正文中尽量使用语义化中文术语，例如“用户交互历史”“候选物品集”“最终推荐结果”“长思维链推理”“短思维链推理”。
- 代码变量名可以保留在脚本中，但论文正文应避免直接出现实现层面的变量名。
- `papers/*.docx`、`papers/*.pdf`、`models/`、`archives/*.zip` 等大文件默认不提交。
- 新增实验结果应同时更新对应 README、论文待办事项和 `AGENT.md`。

更多协作记录见根目录 `AGENT.md`。
