# HardNegative_CoT_Similarity

本目录用于构造 DPO 偏好优化阶段的难负样本。整体目标是从同一条用户交互历史和候选物品集中构造“形式上合理、但推理或决策存在错误”的拒绝样本，使偏好优化不仅学习最终推荐结果，还能学习推理过程与推荐决策之间的一致性。

## 样本构造思路

原始 Amazon 序列推荐数据只包含用户交互历史、候选物品集和最终推荐结果，不包含推理过程。因此，本项目先使用长思维链生成模型得到四段式推理标签，再在此基础上构造不同类型的难负样本。

四段式推理结构包括：

1. User Profile Understanding：用户画像理解。
2. Item Feature Analysis：物品特征分析。
3. Matching Logic Reasoning：匹配逻辑推理。
4. Recommendation Decision：推荐决策。

## 难负样本类型

### 过程错误型负样本

过程错误型负样本保留正确的最终推荐决策，但替换前三段推理过程，使样本呈现“结论正确、推理过程错误”的特征。该设置用于约束模型不要只依赖最终答案模式，而要关注推理过程是否与用户历史和候选集合一致。

对应脚本：

```powershell
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
```

### 决策错误型负样本

决策错误型负样本保留前三段正确推理过程，但替换最终推荐决策，使样本呈现“推理过程较合理、最终决策错误”的特征。该设置更贴近推荐任务中的关键错误，即模型已经形成一定匹配分析，但最终命中候选项失败。

对应脚本：

```powershell
python HardNegative_CoT_Similarity/generate_rejected_cot_correct_reasoning_wrong_decision.py
```

### 短思维链负样本

短思维链负样本由本地部署的 Qwen2.5-7B-Instruct 生成，用于与 DeepSeek-Chat API 生成的长思维链推理形成偏好对比。该设置用于检验长推理监督是否能够提供更充分的用户偏好建模信息。

### 过程错误优先混合负样本

过程错误型负样本的生成数量通常少于决策错误型负样本，原因是词嵌入相似度筛选需要同时满足候选可替换性和推理误导性，部分样本无法找到足够合适的替换推理。相比之下，决策错误型负样本只需要在候选物品集中替换最终决策，生成覆盖率通常更高。

因此，项目采用“过程错误优先补全”的混合方式：优先保留过程错误型负样本；当某条样本无法生成过程错误型负样本时，再使用决策错误型负样本补齐。该命名比“覆盖式组合”更直接，强调其作用是用更强的过程级扰动优先占位，并用决策级扰动保证训练序列完整。

对应脚本：

```powershell
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py
```

## 推荐执行流程

建议按照以下顺序运行：

```powershell
python HardNegative_CoT_Similarity/generate_rejected_cot_wrong_reasoning_correct_decision.py
python HardNegative_CoT_Similarity/generate_rejected_cot_correct_reasoning_wrong_decision.py
python HardNegative_CoT_Similarity/merge_hard_negatives_wrcd_over_crwd.py
```

执行完成后，需要检查每类输出样本数量、缺失样本编号和最终合并文件的覆盖率，避免训练阶段出现正负样本无法一一对应的问题。

## 输出文件说明

常见输出包括：

- 过程错误型负样本文件：用于表示推理过程被替换、推荐决策保持正确的拒绝样本。
- 决策错误型负样本文件：用于表示推理过程保持正确、推荐决策被替换的拒绝样本。
- 混合负样本文件：用于 DPO 训练的最终负样本序列。
- 日志文件：记录替换来源、相似度匹配、生成失败和合并统计。

输出文件名可能随数据集和实验阶段变化，实际使用时以当前实验目录中的最新结果为准。

## 与论文表述的对应关系

论文正文中应使用语义化表述，避免直接暴露脚本变量名或文件名。建议采用如下表述：

- wrong reasoning with correct decision：过程错误型负样本。
- correct reasoning with wrong decision：决策错误型负样本。
- short chain-of-thought negative sample：短思维链负样本。
- process-error-prioritized hybrid negative sample：过程错误优先混合负样本。

## 注意事项

- 构造负样本前，应确认正样本中的四段式推理已完成纠错并与最终推荐结果一致。
- 对新数据集重复实验时，应先完成长思维链生成、纠错分离和正样本合并，再构造难负样本。
- 难负样本构造只应使用训练集内部信息，不能接触测试集答案。
- 论文中不要直接写入脚本名称、临时文件名或源代码变量名；这些内容只保留在项目文档和实验记录中。
