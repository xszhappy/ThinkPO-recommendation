# 使用方法与简短思路（方案 A：同决策 + 只替换 1/2/3 CoT）

本文件用于说明：如何基于 `Long_CoT_Generate/train_long_cot_gt.json` 自动构造 DPO 训练用的 `wrong_long_cot` rejected 数据（只用于你 `Reasoning_DPO/dpo.py` 里的 `wrong_long_cot` 分支）。

## 目标

对于每条输入样本（anchor），在“同决策组”内用 CoT 文本相似度检索相近样本，把邻居的思维链部分替换到 anchor 上，生成更难的 rejected（hard negative）。

## 方案 A 的核心约束（必须满足）

1. **同决策检索**

   - 默认用 `recommendation_decision` 作为“决策分组键”（更稳定、通常有重复）
   - 可选用 `--group_by cot4` 改为 `long_cot_reasoning["4"]` 分组（通常是自由文本，可能几乎不重复）
   - 若你仍想按 `cot4` 来分组：建议用 `--group_by cot4_normalized`（会从 `cot4` 里抽取尽量稳定的推荐标签）
2. **只替换 CoT 的推理步骤**

   - rejected 的 `long_cot_reasoning["1"] / ["2"] / ["3"]` 使用邻居样本的
   - rejected 的 `long_cot_reasoning["4"]` **保留 anchor 原样**（确保“最终决策固定”）
3. **其他部分固定不变**

   - `history`、`candidates`、`recommendation_decision` 均继承 anchor
4. **输出中不要出现 `status`**

   - 避免被你现有 `Reasoning_DPO/dpo.py` 的 `status` 过滤逻辑误当作 `still_rejected`

## 输入与输出

### 输入

- `--input_json`：`Long_CoT_Generate/train_long_cot_gt.json`

### 输出

- `--output_json`：一个 **JSON dict**
  - 形式：`{ "0": {...}, "1": {...}, ... }`
  - 每个 value 至少包含以下字段（并且不含 `status`）：
    - `history`
    - `candidates`
    - `recommendation_decision`
    - `long_cot_reasoning`（建议是 dict，包含 `1/2/3/4`）

该输出结构与 `Reasoning_DPO/dpo.py` 的 `load_json_data()`（会把 dict 的 values 转成 list）兼容。

## 运行命令

如果你当前机器没有 embedding 模型缓存、且无法联网，可以先用 `--group_stats_only` 只统计分组大小（不下载模型），确认邻居分组不会退化：
```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py ^
  --input_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt_subset200.json ^
  --output_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/_tmp_group_stats.json ^
  --group_stats_only ^
  --group_by cot4 ^
  --decision_strip
```

### 1) 最简用法（脚本内置默认参数）

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
```

默认行为：
- 输入：`Long_CoT_Generate/train_long_cot_gt.json`
- 输出：`Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json`
- 模型：本地目录会在 `models/embeddings/` 下自动识别，优先使用 `bge-large-en-v1.5`（或 `models--BAAI--bge-large-en-v1.5`），否则退回 `bge-base-en-v1.5`
- 离线：默认离线（如需联网下载，添加 `--allow_online`）
- 相似度：`pooling=mean`、`max_length=512`
- 检索：`topk_neighbors=50`，大组会先扩大候选池再精确重排

### 2) 正常联网/已缓存 embedding 模型

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py ^
  --input_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt.json ^
  --output_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json ^
  --embedding_model BAAI/bge-large-en-v1.5 ^
  --batch_size 32 ^
  --max_length 256 ^
  --num_rejected_per_anchor 1 ^
  --topk_neighbors 10 ^
  --pooling cls ^
  --group_by recommendation_decision
```

如果你想“仍然按 cot4 分组”，但避免因为文本几乎不重复导致分组退化，可以改为：

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py ^
  --input_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt.json ^
  --output_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json ^
  --embedding_model BAAI/bge-large-en-v1.5 ^
  --batch_size 32 ^
  --max_length 256 ^
  --num_rejected_per_anchor 1 ^
  --topk_neighbors 10 ^
  --pooling cls ^
  --group_by cot4_normalized
```

只想快速生成固定数量（例如 200 条），可以加总量上限参数：
```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py ^
  --input_json ... ^
  --output_json ... ^
  --max_total_rejected 200
```

### 3) 离线/本地没有联网（必须指定本地 embedding 目录）

把 `--embedding_model` 指向你本地已经下载好的模型目录，并加入 `--local_files_only`：

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py ^
  --input_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt.json ^
  --output_json D:/Desktop/毕设/TPO/ThinkPO-recommendation/Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json ^
  --embedding_model D:/path/to/bge-large-en-v1.5 ^
  --local_files_only ^
  --batch_size 32 ^
  --max_length 256 ^
  --num_rejected_per_anchor 1 ^
  --topk_neighbors 10 ^
  --pooling cls
```

## 关键参数速查

- `--num_rejected_per_anchor`：每个 anchor 生成多少条 rejected（例如 1/2/5）
- `--topk_neighbors`：在相似度候选中先取多少个邻居再挑 selected（脚本内部会在候选里选）
- `--max_length`：embedding 编码时的截断长度（CoT 很长时建议 128~256 起步）
- `--pooling`：`cls` 或 `mean`（一般 `cls` 先跑；如果效果不好再试 `mean`）
- `--decision_strip`：对 `long_cot_reasoning["4"]` 做 `.strip()` 以减少因空格导致的分组偏差（默认开启，可用 `--no_decision_strip` 关闭）
- `--use_faiss`：可选（FAISS 加速）；当前脚本保留了“无需 FAISS 也能跑”的精确/子集搜索逻辑

## 与 `Reasoning_DPO/dpo.py` 的对齐检查（建议你跑完先做）

1. 输出 JSON 是否是 dict（不是 list）
2. 任意取一条 rejected：
   - 是否包含 `history` / `candidates` / `recommendation_decision`
   - 是否包含 `long_cot_reasoning["4"]`（决策句）
3. 输出是否不包含 `status`

如果上述都满足，`Reasoning_DPO/dpo.py` 的 wrong_long 配对逻辑应能按 `history+candidates` key 正常匹配到同一 prompt 的 rejected。
