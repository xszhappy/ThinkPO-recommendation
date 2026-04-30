# AGENT.md

本文件是当前仓库的全局协作日志和接手指南，用于帮助后续继续维护实验、论文和 GitHub 提交。除非用户明确要求，归档目录只读，当前主线以根目录各模块和 `papers/` 为准。

## 当前仓库目标

项目服务于本科毕业设计“基于长思维链推理的兴趣预测”。核心研究路线是：在候选集合推荐任务中构造长思维链推理监督，通过 SFT 学习四段式推理模板，再通过 DPO 强化高质量推理与正确推荐决策。

## 当前关键结论

- Amazon-Electronics 是主实验数据集，采用留一法构造训练、验证和测试样本。
- Home & Kitchen 是新增迁移验证数据集，使用与 Amazon-Electronics 一致的数据构建方式。
- 长思维链由 DeepSeek-Chat API 生成。
- 短思维链由本地 Qwen2.5-7B-Instruct 生成。
- 四段式推理结构固定为 User Profile Understanding、Item Feature Analysis、Matching Logic Reasoning、Recommendation Decision。
- 主指标为 HitRatio@1，ValidRatio 用于衡量输出是否能稳定映射回候选集合。
- 当前论文中应避免直接出现代码变量名和文件名，优先使用语义化中文表述。

## 当前数据与实验入口

- 长思维链生成：`Long_CoT_Generate/`
- 短思维链生成：`Short_CoT_Generate/`
- 难负样本构造：`HardNegative_CoT_Similarity/`
- 正样本筛选：`PositiveSample_Filtering/`
- SFT 训练：`Reasoning_SFT/`
- DPO 训练：`Reasoning_DPO/`
- DPO 消融：`Reasoning_DPO_Ablation/`
- 评测：`Reasoning_Eval/`
- 基线模型：`SequenceRec_Baselines/`
- 论文材料：`papers/`
- 论文目录入口：`papers/README.md`

## Home & Kitchen 当前状态

Home & Kitchen 的长思维链生成、GT 纠错、异常样本剔除、难负样本构造和正样本筛选已经形成训练可用文件。后续训练只需要保留 Base、SFT 和当前最优 DPO 策略，不需要完整复跑 Amazon-Electronics 上的所有消融组合。

推荐使用：

- `Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_clean.json`
- `Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_merged_hard_negatives_process_priority.json`
- `Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_top4000_reason_decision_similarity.json`

## 论文维护规则

- 论文正文统一使用“用户交互历史”“候选物品集”“最终推荐结果”“长思维链推理”“短思维链推理”等术语。
- 不在论文正文直接写 `history`、`candidates`、`answer`、`wrcd`、`crwd`、脚本文件名或评测 JSON 文件名，除非是在变量对应说明中。
- 公式应使用 Word 插入公式方式生成，不使用公式截图。
- `Acc` 的下标 `cand` 和 `Hit` 的下标 `in-pool` 必须显示为真实下标，不写成 `Acc_(cand)` 或 `Hit_(in - pool)`。
- 参考文献按正文首次引用顺序编号。
- 论文中关于 DeepSeek 的生成来源统一写作 DeepSeek-Chat API，不写具体内部模型版本。

## Git 与文件提交规则

- `models/`、训练 checkpoint、评测 `results/`、生成 `outputs/`、`archives/*.zip` 不提交。
- `papers/*.docx`、`papers/*.pdf`、渲染检查目录和参考文献原文不提交。
- `papers/*.py`、`papers/*.tex` 和必要的 `papers/*.md` 可以提交。
- `archives/` 中已经提交的目录是阶段性快照，后续不建议继续改动；如需新归档，优先生成压缩包并保留本地，不上传 GitHub。

## 最近一次维护记录

- 清理并重写了核心 README 文档，修复乱码和缺失说明。
- 新增本文件作为全局日志。
- 保留 `papers` 代码文件的 GitHub 可见性，同时继续忽略论文产物和大文件。
- 已从提交历史中移除超过 GitHub 100MB 限制的归档 zip。

## 后续建议

- 如果新增 Home & Kitchen 训练结果，应先更新 `Reasoning_Eval/README.md`，再同步论文第 5 章和相关表格。
- 如果新增图表，优先保存生成脚本和数据来源说明，而不是只保存图片。
- 如果继续修改论文，先更新 `papers/要点整理.md` 或相关待办文件，再改正文，避免术语口径再次分散。
