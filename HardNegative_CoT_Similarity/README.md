# HardNegative_CoT_Similarity

## 用途

为 DPO 构造难负样本（hard negatives）。

## 两类样本

- `WR+CD`（wrong reasoning + correct decision）  
  脚本：`generate_rejected_cot_wrong_reasoning_correct_decision.py`
- `CR+WD`（correct reasoning + wrong decision）  
  脚本：`generate_rejected_cot_correct_reasoning_wrong_decision.py`

## 快速命令

```bash
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
python HardNegative_CoT_Similarity/generate_rejected_cot_correct_reasoning_wrong_decision.py
```

## 输入输出

- 默认输入：`Long_CoT_Generate/train_long_cot_gt.json`
- 默认输出：对应 `*_wrong_reasoning_correct_decision.json` / `*_correct_reasoning_wrong_decision.json`
- 可选日志：`--replace_log_json`（未设置时自动生成 `*_replacement_log.json`）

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

- 两脚本均支持 `tqdm` 进度条
- 两脚本均支持替换日志：`--replace_log_json`
- 若不显式提供日志路径，自动生成同名后缀文件：`*_replacement_log.json`
- 输出格式与 `Reasoning_DPO/dpo.py` 兼容（JSON dict 结构）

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
- `--replace_log_json`：替换日志路径

WR+CD 额外常用参数：

- `--group_by`：`recommendation_decision` / `cot4` / `cot4_normalized`
- `--group_stats_only`：仅输出分组统计（不生成样本）

## 5. 关于“方案 A 产量较低”

WR+CD 必须“同决策组替换”，当分组里大量样本是 singleton（组大小=1）时，无法找到可替换邻居，产量会自然受限。这是标签约束导致的预期现象，不是脚本错误。

## 6. 输出文件约定

- WR+CD 默认输出：`Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json`
- CR+WD 默认输出：`Long_CoT_Generate/train_long_cot_gt_correct_reasoning_wrong_decision.json`
- 替换日志默认输出：对应 `output_json` 同目录同名后缀 `*_replacement_log.json`

