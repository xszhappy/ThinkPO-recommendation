# PositiveSample_Filtering

该目录用于正样本筛选。核心思想是对长思维链正样本中的推理部分和最终决策部分分别进行语义编码，计算二者余弦相似度，并选择一致性较高的样本作为优质正样本参与 DPO 训练。

## 核心脚本

- `select_positive_by_reason_decision_similarity.py`：计算推理-决策一致性分数并筛选 Top-N 正样本。

## 方法说明

对每条正样本：

1. 取前三段推理内容作为推理文本。
2. 取 Recommendation Decision 作为决策文本。
3. 使用 embedding 模型分别编码推理文本和决策文本。
4. 计算余弦相似度。
5. 按相似度排序，选取前 N 条高一致性样本。

该筛选只使用训练集内部文本，不使用测试集样本或测试集标签，因此不构成测试集信息泄漏。

## 常用命令

```powershell
cd PositiveSample_Filtering
python select_positive_by_reason_decision_similarity.py
```

## 输出

- `*_top*_reason_decision_similarity.json`：筛选后的正样本。
- `*_reason_decision_similarity_scores.json`：样本级一致性得分。

## 论文表述建议

论文中建议称为“基于推理-决策一致性的正样本筛选”，不要直接写脚本名或变量名。
