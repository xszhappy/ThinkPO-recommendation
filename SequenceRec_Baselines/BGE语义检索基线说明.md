# BGE 语义检索基线说明

BGE 语义检索基线用于衡量仅依靠文本语义相似度进行候选选择时的效果。该基线不生成推理过程，也不进行 SFT 或 DPO 训练。

## 方法流程

1. 将用户交互历史整理为查询文本。
2. 将候选物品标题整理为候选文本。
3. 使用 BGE embedding 模型分别编码查询文本和候选文本。
4. 计算余弦相似度。
5. 选择相似度最高的候选物品作为最终推荐结果。

## 默认模型

脚本会优先查找本地模型：

```text
models/embeddings/bge-large-en-v1.5
models/embeddings/models--BAAI--bge-large-en-v1.5
```

如果本地不存在，则回退到 `BAAI/bge-large-en-v1.5`。

## 常用命令

```powershell
cd SequenceRec_Baselines
python evaluate_bge_retrieval.py --save_path ../Reasoning_Eval/results/eval_bge_large_retrieval.json
```

## 论文表述建议

论文中建议称为“BGE 语义检索基线”。该基线体现商品标题语义在候选集合推荐中的作用，可与传统序列模型和生成式推理模型形成互补对照。
