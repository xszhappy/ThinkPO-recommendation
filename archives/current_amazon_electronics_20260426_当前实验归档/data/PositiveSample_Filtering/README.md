## PositiveSample_Filtering：基于推理与决策一致性的正样本筛选

本目录用于从“正样本训练集”中筛选更优质的样本子集，用于后续训练或对比实验。

核心思路是：对每条样本的

- 推理部分（通常是第 1 到第 3 步）
- 决策部分（通常是第 4 步或最终推荐）

分别做向量表示，然后计算两者相似度。相似度越高，表示该样本的推理表达与最终决策在语义上更一致，更可能是质量较高、结构更清晰的正样本。

---

## 1. 脚本

- `select_positive_by_reason_decision_similarity.py`

功能：

1. 读取输入 JSON（默认是长推理正样本数据）
2. 为每条样本构造两段文本：推理段、决策段
3. 分别编码成向量并计算余弦相似度
4. 按相似度从高到低排序，选取前 N 条输出为新的 JSON

---

## 2. 默认输入输出

默认输入：

- `Long_CoT_Generate/train_long_cot_gt.json`

默认输出：

- `Long_CoT_Generate/train_long_cot_gt_top_reason_decision_similarity.json`

输出格式是 JSON dict（`{"0": {...}, "1": {...}}`），可直接被后续训练脚本读取。

---

## 3. 运行示例

在仓库根目录运行：

```bash
python PositiveSample_Filtering/select_positive_by_reason_decision_similarity.py --top_n 2000
```

保存排序分数（便于抽查 top 样本）：

```bash
python PositiveSample_Filtering/select_positive_by_reason_decision_similarity.py \
  --top_n 2000 \
  --save_scores_json PositiveSample_Filtering/_tmp_top_scores.json
```

---

## 4. 常用参数

- `--top_n`：保留多少条样本
- `--min_reason_chars`：推理文本太短则跳过（默认 30）
- `--min_decision_chars`：决策文本太短则跳过（默认 5）
- `--embedding_model`：本地 embedding 模型目录或模型名
- `--pooling`：向量池化方式（默认 mean）
- `--max_length`：编码截断长度（默认 512）

---

## 5. 说明与注意

1. 相似度是“推理段向量”和“决策段向量”的语义一致性分数，并不直接等价于推荐准确率。
2. 若你希望进一步提升筛选质量，可在筛选后再结合其它条件（例如输出长度范围、结构完整性）做二次过滤。

