# SequenceRec_Baselines

该目录保存序列推荐和语义检索基线。基线用于说明传统序列建模、语义检索和生成式推理模型在同一候选集合推荐任务上的差异。

## 已实现基线

- `SASRec`：基于自注意力的序列推荐模型。
- `BERT4Rec`：基于双向 Transformer 的序列推荐模型。
- `BGE-large-en-v1.5`：语义检索基线，将用户交互历史和候选物品标题编码为向量后按余弦相似度排序。

## 训练

```powershell
cd SequenceRec_Baselines
python train.py --model sasrec
python train.py --model bert4rec
```

常用参数：

- `--train_json`：训练样本，默认 `../train_prompt.json`。
- `--test_json`：测试样本，默认 `../test_prompt_formatted.json`。
- `--max_len`：历史序列截断长度。
- `--epochs`：训练轮数。
- `--lr`：学习率。
- `--wandb_mode`：`online`、`offline` 或 `disabled`。

## 评测

```powershell
python evaluate.py --model_dir ../models/seqrec_baselines/sasrec --save_path ../Reasoning_Eval/results/eval_sasrec_baseline.json
python evaluate.py --model_dir ../models/seqrec_baselines/bert4rec --save_path ../Reasoning_Eval/results/eval_bert4rec_baseline.json
```

BGE 语义检索基线：

```powershell
python evaluate_bge_retrieval.py --save_path ../Reasoning_Eval/results/eval_bge_large_retrieval.json
```

## 输出

- 模型权重默认保存到 `../models/seqrec_baselines/`。
- 评测结果建议保存到 `../Reasoning_Eval/results/`。
- 论文中只引用汇总后的 HitRatio@1，不直接引用脚本路径或中间变量名。

## 注意事项

- 传统序列模型主要依赖离散物品标识，不能直接利用商品标题的细粒度语义。
- BGE 检索基线不进行生成式推理，但能较好利用用户历史与候选标题的语义相似度。
- 与生成式模型对比时，应保持同一测试集、同一候选集合和同一 HitRatio@1 计算规则。
