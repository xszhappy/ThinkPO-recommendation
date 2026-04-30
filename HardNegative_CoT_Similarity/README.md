# HardNegative_CoT_Similarity

## 用途

为 DPO 构造难负样本（hard negatives）。

## 两类样本

- `WR+CD`（wrong reasoning + correct decision）  
  脚本：`generate_rejected_cot_wrong_reasoning_correct_decision.py`
- `CR+WD`（correct reasoning + wrong decision）  
  脚本：`generate_rejected_cot_correct_reasoning_wrong_decision.py`

## 合并（提升覆盖率）

由于 `WR+CD` 需要在“同决策组”内检索邻居，生成数量往往小于 `CR+WD`。可将两者合并成一个更完整的 rejected 集合：

- 合并策略：同一条任务（history + candidates）若两者都存在，则 **WR+CD 覆盖 CR+WD**；否则用 CR+WD 补齐。
- 脚本：`merge_hard_negatives_wrcd_over_crwd.py`

## 快速命令

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
python HardNegative_CoT_Similarity/generate_rejected_cot_correct_reasoning_wrong_decision.py
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py
```

## 输入输出

- 默认输入：`Long_CoT_Generate/train_long_cot_gt.json`
- 默认输出：对应 `*_wrong_reasoning_correct_decision.json` / `*_correct_reasoning_wrong_decision.json`

## 常用参数

- `--input_json`, `--output_json`
- `--num_rejected_per_anchor`, `--topk_neighbors`
- `--use_faiss`
- WR+CD 额外：`--group_by`, `--group_stats_only`

# HardNegative_CoT_Similarity 模块说明

本模块用于生成 DPO 的难负样本（hard negatives），当前包含两种互补策略：

- `WR+CD`（wrong reasoning + correct decision）：思维链错误、决策正确
- `CR+WD`（correct reasoning + wrong decision）：思维链正确、决策错误

对应脚本：

- `generate_rejected_cot_wrong_reasoning_correct_decision.py`
- `generate_rejected_cot_correct_reasoning_wrong_decision.py`

## 1. 两种方案的核心区别

### 1.1 WR+CD（方案 A）

- 邻居检索在“同决策组”内进行（默认按 `recommendation_decision` 分组）
- 替换 `long_cot_reasoning["1"]`, `["2"]`, `["3"]`
- 保留 `long_cot_reasoning["4"]` 与 `recommendation_decision`

用途：让模型学习“推理过程错也应被拒绝”，但不改变最终标签。

### 1.2 CR+WD（方案 B）

- 邻居从全局检索，再过滤“不同决策”的样本
- 保留 `long_cot_reasoning["1"]`, `["2"]`, `["3"]`
- 替换 `long_cot_reasoning["4"]`，并将 `recommendation_decision` / `original_recommendation` 更新为错误决策

用途：让模型学习“即便推理过程看起来合理，只要结论错就应被拒绝”。

## 2. 当前实现状态（已同步）

- 输出格式与 DPO 训练脚本兼容（JSON dict 结构）
- 不写入 `status` 字段（避免被当作 still_rejected 过滤）

## 3. 快速使用

### 3.1 生成 WR+CD

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
```

### 3.2 生成 CR+WD

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_correct_reasoning_wrong_decision.py
```

## 4. 常用参数

- `--input_json`：输入长思维链 GT（默认 `Long_CoT_Generate/train_long_cot_gt.json`）
- `--output_json`：输出文件路径
- `--num_rejected_per_anchor`：每个 anchor 生成的 rejected 数量
- `--topk_neighbors`：候选邻居数量
- `--use_faiss`：启用 Faiss 加速近邻检索

WR+CD 额外常用参数：

- `--group_by`：`recommendation_decision` / `cot4` / `cot4_normalized`
- `--group_stats_only`：仅输出分组统计（不生成样本）

## 5. 关于“方案 A 产量较低”

WR+CD 必须“同决策组替换”，当分组里大量样本是 singleton（组大小=1）时，无法找到可替换邻居，产量会自然受限。这是标签约束导致的预期现象，不是脚本错误。

## 6. 输出文件约定

- WR+CD 默认输出：`Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json`
- CR+WD 默认输出：`Long_CoT_Generate/train_long_cot_gt_correct_reasoning_wrong_decision.json`

## 7. 合并两种 hard negative（WR+CD 覆盖 CR+WD）

### 7.1 默认合并（推荐）

```bash
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py
```

默认输入：
- `Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json`
- `Long_CoT_Generate/train_long_cot_gt_correct_reasoning_wrong_decision.json`

默认输出：
- `Long_CoT_Generate/train_long_cot_gt_merged_hard_negatives_wrcd_over_crwd.json`

### 7.2 可选：同一 key 保留多条记录

默认每个 key 只保留一条记录（优先覆盖率）。若你希望同一 key 保留多条 rejected（训练阶段再随机抽取），可用：

```bash
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py --keep_all_wrcd_per_key
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py --keep_all_crwd_per_key
```

# 2026-04-26 实验结论：过程错误优先混合负样本

待办事项1对应的过程错误优先混合负样本实验已经完成。该实验以 CR+WD（推理正确但决策错误）负样本序列为基础，在存在 WR+CD（推理错误但决策正确）负样本的位置优先使用 WR+CD 进行覆盖，最终得到：

- WR+CD 原始样本数：2564
- CR+WD 原始样本数：6755
- 过程错误优先混合样本数：6755
- 评测文件：`Reasoning_Eval/results/eval_dpo_metrics_wrcd_crwd.json`
- 候选级准确率：36.53%
- 入池命中率：98.73%
- 平均输出长度：506.55 tokens

该结果没有超过当前最优的“仅 WR+CD 负样本”设置（38.07%），因此在论文中应作为探索性组合消融，而不是新的最优方案。它支持的结论是：过程错误优先混合负样本能够补足样本规模，但如果混入的错误来源降低了偏好边界的一致性，增加样本量并不必然带来更高准确率。
