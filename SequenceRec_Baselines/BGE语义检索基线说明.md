# BGE-large-en 语义检索基线说明

## 1. 基线目的

BGE-large-en 语义检索基线用于补充 SASRec 与 BERT4Rec 之外的文本语义基线。与纯 ID 序列推荐模型不同，该基线直接利用候选物品标题文本，能够更公平地反映“用户交互历史与候选物品语义匹配”这一任务设置。

## 2. 实现方式

脚本位置：

- `SequenceRec_Baselines/evaluate_bge_retrieval.py`

本地模型位置：

- `models/embeddings/models--BAAI--bge-large-en-v1.5`

评测输入：

- `test_prompt_formatted.json`

正式结果输出：

- `Reasoning_Eval/results/eval_bge_large_retrieval.json`

该基线将用户交互历史构造成查询文本，将每个候选物品标题构造成候选文本，分别使用 BGE-large-en-v1.5 编码为归一化向量，并根据余弦相似度选择得分最高的候选物品作为最终推荐结果。

默认历史表示方式为 `concat`，即将用户交互历史拼接为整体兴趣描述后编码。该方式能够保留用户历史行为的整体语义上下文，适合作为论文中的正式 BGE 语义检索基线。

## 3. 运行命令

在 `SequenceRec_Baselines` 目录下运行：

```bash
python evaluate_bge_retrieval.py --history_mode concat --save_path ../Reasoning_Eval/results/eval_bge_large_retrieval.json
```

如需复现实验中的其他历史表示方式：

```bash
python evaluate_bge_retrieval.py --history_mode mean --save_path ../Reasoning_Eval/results/eval_bge_large_retrieval_mean.json
python evaluate_bge_retrieval.py --history_mode last --save_path ../Reasoning_Eval/results/eval_bge_large_retrieval_last.json
```

## 4. 当前结果

在测试集 1500 条样本、每条样本 6 个候选物品的设置下，当前结果如下：

- BGE-large-en 检索基线（concat）：35.20%，即 528/1500
- BGE-large-en 检索基线（mean）：32.00%，即 480/1500
- BGE-large-en 检索基线（last）：31.67%，即 475/1500

其中 `concat` 版本表现最好，建议作为论文主表中的 BGE 语义检索基线；`mean` 和 `last` 可作为补充说明或不写入主表。

## 5. 论文表述建议

论文中可将该基线命名为“BGE 语义检索基线”或“文本语义检索基线”。建议说明该方法不生成思维链，也不经过 SFT 或 DPO 训练，而是直接基于用户交互历史与候选物品标题之间的语义相似度进行候选排序。

该结果明显高于 SASRec 与 BERT4Rec，说明在当前 Amazon-Electronics 候选预测任务中，候选物品标题语义对最终推荐判断具有重要作用。因此，论文中可以将 BGE 语义检索基线作为比传统纯 ID 序列推荐更公平、更有解释力的外部参照。
