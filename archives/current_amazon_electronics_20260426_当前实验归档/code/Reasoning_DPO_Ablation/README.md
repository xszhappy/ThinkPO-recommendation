## Reasoning_DPO_Ablation：DPO 负样本消融训练说明

本目录用于做 DPO（偏好优化）的**消融实验**，核心目的是在相同的正样本（长推理 + 正确推荐）基础上，分别替换不同类型的负样本（rejected），观察它们对最终推荐正确率与输出行为的影响。

本消融脚本支持三种模式：

- `short_only`：只使用“短推理”作为负样本  
- `wrong_only`：只使用“错误推理/错误决策”作为负样本  
- `both`：同时使用两类负样本（等价于主 DPO 训练的双路配对方式）

---

## 1. 输入数据要求

消融训练会读取三份数据，并通过“同一条推荐任务”的键进行对齐配对。

### 1.1 长推理正样本（chosen）

- 字段应至少包含：`history`、`candidates`、`long_cot_reasoning`、以及最终推荐字段（通常是 `recommendation_decision` 或 `answer`）。
- 训练中会将长推理展开为文本，并在末尾追加最终推荐。

### 1.2 短推理负样本（rejected，short）

- 字段应至少包含：`history`、`candidates`、`short_cot_reasoning`，以及最终推荐字段（通常是 `recommendation_decision` 或 `answer`）。
- 仅在 `short_only` 或 `both` 模式下使用。

### 1.3 错误负样本（rejected，wrong）

- 字段应至少包含：`history`、`candidates`，以及一个可用的“错误推荐”字段：
  - 优先读取 `original_recommendation`
  - 否则读取 `recommendation_decision` 或 `final_recommendation`
- 若错误样本同时带有一段长推理，会被作为错误推理文本；若缺失长推理，则会使用一个简化的错误说明模板作为兜底。
- 仅在 `wrong_only` 或 `both` 模式下使用。

---

## 2. 任务对齐方式（配对键）

为了保证 chosen 和 rejected 来自同一条推荐任务，脚本使用如下信息生成键：

- 历史行为列表按顺序拼接
- 候选集合按候选编号排序后拼接

只要三份数据中 `history` 与 `candidates` 对齐一致，就能配对成功。

---

## 3. 运行方式

建议在本目录下运行。脚本使用命令行方式传参（Fire 风格）。

### 3.1 只做 short 负样本消融

```bash
python dpo_ablation.py train --pair_mode short_only
```

### 3.2 只做 wrong 负样本消融（关闭 short rejected）

```bash
python dpo_ablation.py train --pair_mode wrong_only
```

这是做“只输入 wrong_rejected”的推荐方式。

### 3.3 同时使用两类负样本

```bash
python dpo_ablation.py train --pair_mode both
```

---

## 4. 常用参数（建议只改你关心的）

- `pair_mode`：消融模式（`short_only` / `wrong_only` / `both`）
- `learning_rate`：学习率（常用 1e-6 左右做细调）
- `beta`：偏好强度（影响训练饱和速度）
- `cutoff_len`：序列长度上限（越大越占显存）
- `num_train_epochs`：训练轮数（偏好优化常见现象是后期易饱和）
- `warmup_ratio`：warmup 比例（有助于稳定训练）

数据路径相关：

- `long_cot_dataset`：长推理正样本
- `short_cot_dataset`：短推理负样本
- `rejected_dataset`：错误负样本（可用 hard negative 合并后的文件）

---

## 5. 输出产物

### 5.1 模型输出目录

为避免不同消融覆盖写入，脚本会自动把 `pair_mode` 追加到输出目录末尾，例如：

- `../models/dpo_ablation_qwen2.5_7b/short_only/`
- `../models/dpo_ablation_qwen2.5_7b/wrong_only/`
- `../models/dpo_ablation_qwen2.5_7b/both/`

训练完成后会保存最终 checkpoint，供后续统一评测使用。

### 5.2 格式化训练数据

会额外保存本次消融构造后的偏好对数据（便于抽查与复现），路径形如：

- `.../formatted_data_<pair_mode>/train_dpo_formatted.json`
- `.../formatted_data_<pair_mode>/val_dpo_formatted.json`

---

## 6. 常见问题

### 6.1 只做 wrong_only 时，short 数据是否必须存在

不必须参与配对，但建议路径保持可用，避免误配置导致加载报错。真正决定是否使用 short 负样本的是 `pair_mode`。

### 6.2 wrong 负样本为什么必须有 original_recommendation

因为消融脚本需要一个明确的“错误最终推荐”来构造 rejected completion。若没有该字段，会尝试从其他字段读取，但最好在数据预处理时就补齐，避免出现空 rejected。

