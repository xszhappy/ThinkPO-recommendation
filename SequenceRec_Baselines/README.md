## SequenceRec Baselines

本目录提供两个序列推荐基线模型：

- SASRec
- BERT4Rec

用于在“用户历史 -> 候选集合打分 -> 选出最终推荐”任务上做基线训练与测试对比。

### 数据来源

- 训练集：`../train_prompt.json`
- 测试集：`../test_prompt_formatted.json`

脚本会自动完成：

1. 训练集与测试集字段解析
2. 物品词表构建（训练 + 测试联合）
3. 模型训练
4. 测试集候选打分评估

---

## 1) 训练

在 `SequenceRec_Baselines` 目录下运行：

### 训练 SASRec

```bash
python train.py --model sasrec --max_len 50
```

### 训练 BERT4Rec

```bash
python train.py --model bert4rec --max_len 50 --mask_prob 0.2
```

说明：如果不手动传参，脚本会自动使用基于验证集选择后的配置。  
- SASRec 默认：`lr=5e-4`, `batch_size=256`, `epochs=5`, `dropout=0.3`  
- BERT4Rec 默认：`lr=2e-4`, `batch_size=256`, `epochs=5`, `dropout=0.2`
- 默认会接入 WandB，项目名：`recommendation-system-baseline-models`

可选 WandB 参数：

- `--wandb_project`：WandB 项目名（默认 `recommendation-system-baseline-models`）
- `--wandb_run_name`：运行名称（默认按模型自动命名）
- `--wandb_mode`：`online` / `offline` / `disabled`

训练完成后会输出到：

- `../models/seqrec_baselines/sasrec/`
- `../models/seqrec_baselines/bert4rec/`

包含：

- `model.pt`
- `vocab.json`

---

## 2) 测试评估

### 评估 SASRec

```bash
python evaluate.py --model_dir ../models/seqrec_baselines/sasrec --max_len 50 --save_path ../Reasoning_Eval/results/eval_sasrec_baseline.json
```

### 评估 BERT4Rec

```bash
python evaluate.py --model_dir ../models/seqrec_baselines/bert4rec --max_len 50 --save_path ../Reasoning_Eval/results/eval_bert4rec_baseline.json
```

输出文件包含：

- `metrics.accuracy_candidates`
- 每条测试样本的预测与是否正确

---

## 3) 参数建议

- `max_len`：建议 30~100（与历史长度分布相关）
- `d_model`：建议 64/128 起步
- `n_layers`：建议 2~4
- `epochs`：当前数据集序列较短，建议 3~10 起步，结合验证结果提前停止，避免传统序列模型快速过拟合
- `weight_decay`：默认 `1e-4`
- `warmup_ratio`：默认 `0.1`
- `grad_clip`：默认 `5.0`

---

## 4) 说明

这是工程化可运行基线版本，目的是建立与大模型方法的对照参照。当前 Amazon-Electronics 候选预测数据中，原始样本不包含思维链，且测试候选中相当一部分物品缺乏充分的训练正样本交互，因此纯 ID 序列推荐模型的候选级准确率可能接近随机水平。该现象更适合作为传统序列建模方法在本任务上的局限性说明，而不应被解释为模型实现失败。

如需进一步追求更强效果，可继续加入物品文本语义表示、候选感知排序、负采样策略、早停和更系统的验证集调参等。

## 2026-04-26：新增 BGE 语义检索基线

除 SASRec 与 BERT4Rec 外，本目录已补充 `evaluate_bge_retrieval.py`，用于构建文本语义检索基线。该基线不生成思维链，也不进行 SFT/DPO 训练，而是将用户交互历史编码为查询向量，将候选物品标题编码为候选向量，并根据余弦相似度选择最终推荐结果。

当前使用本地 `models/embeddings/models--BAAI--bge-large-en-v1.5` 进行评测，结果如下：

- concat 历史表示：35.20%，528/1500，建议作为论文主表结果。
- mean 历史表示：32.00%，480/1500。
- last 历史表示：31.67%，475/1500。

论文中建议称为“BGE 语义检索基线”或“文本语义检索基线”。该基线明显高于纯 ID 的 SASRec 与 BERT4Rec，说明当前候选预测任务中，用户历史与候选标题之间的文本语义匹配是重要参照。
