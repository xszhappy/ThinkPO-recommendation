# paper_suite_altstyle 图组说明（用于论文）

本目录包含由 `Reasoning_Eval/plots/plot_paper_multi_evidence_altstyle.py` 生成的论文图组（`fig1`~`fig7`）。

## 0) 生成与路径

在 `Reasoning_Eval` 目录下执行（可按需改 `--results-dir` / `--plots-dir`）：

```bash
cd Reasoning_Eval
python plots/paper_suite_altstyle/plot_paper_multi_evidence_altstyle.py --results-dir ./results --plots-dir ./plots/paper_suite_altstyle
```

输出：本目录下同名 `*.png` / `*.pdf`。

---

## 0.1) 图中命名与 `results` 文件名的对应

图上 **DPO(best)**、帕累托标注、长度图例等使用**实验语义简称**（如「WR+CD negatives only」「超参网格 …」），避免直接展示 `only_wrong_reason` 等文件名 stem。  
复现实验与核对数值时，仍以 `Reasoning_Eval/results/eval_dpo_metrics_<stem>.json` 的 **stem** 为准；脚本内映射函数为 `_dpo_metrics_stem_display`（见 `plot_paper_multi_evidence_altstyle.py`）。

**fig4 / fig6 横轴**：难负样本类型使用可读标签（如「WR+CD hard negative」），与数据文件名、JSON 内 `reject_type` 等代码字段含义一致，便于论文叙述。

**图例样式**：`fig6`、`fig6b`、`fig7` 的图例为**右下角 + 白底描边框**（`frameon=True`），避免与曲线/柱上数字重叠。

---

## 1) 每张图能分析什么

### `fig1_stage_progression_alt`
- 作用：展示 Base → SFT → DPO(best) 的阶段提升链路。
- 结论口径：报告绝对准确率 + 增量（`+SFT`, `+DPO`）。
- 注：第三柱「DPO (best)」副标题为**语义化**最优 run 名称（由 `eval_dpo_metrics_*.json` 中准确率最高者选出）。

### `fig2_hparam_heatmap_alt`
- 作用：展示固定切片下（常见为固定 cutoff/warmup/epoch）`lr × beta` 的准确率分布。
- 结论口径：强调高值邻域是否连续（鲁棒区间）而非单点最优。

### `fig2b_hparam_main_effects_alt`
- 作用：受控单因子分析（others fixed），只改变一个参数看准确率变化。
- 结论口径：用于解释“为什么选当前参数组合”。

### `fig3_pareto_accuracy_tokens_alt`
- 作用：展示准确率与输出长度（token 成本）的权衡关系。
- 结论口径：说明最优方案是否位于更优帕累托区域（高准确率且长度不过度增加）。
- 注：各 DPO 散点/标注使用**短语义名**（`compact=True`），避免帕累托图拥挤。

### `fig4_ablation_barh_alt`
- 作用：难负样本类型消融对比（横向条形图）。
- 结论口径：对比「仅短思维链」「仅错长思维链」「仅 WR+CD」「仅 CR+WD」「CR+WD+short-CoT」「无推理」及组合等设置的候选空间准确率。
- 注：纵轴为**可读设置名**（如「WR+CD negative only」「CR+WD + short-CoT」），与 `eval_dpo_metrics_*.json` / `eval_dpo_ablation_metrics_*.json` 一一对应，写作时可直接引用图中用语。

### `fig5_length_combo_barline_alt`
- 作用：固定参考桶（fixed reference buckets）下的长度分段表现，柱子为样本数、折线为准确率。
- 结论口径：强调中高样本区间趋势；当前已截断 `850+` 长尾区间。
- 注：绿色折线图例为 `DPO (best): <短语义名>`，与当前最优 `eval_dpo_metrics_*` run 一致。

### `fig6_hard_negative_stats_combo_alt`
- 作用：每类难负样本的“数据规模（柱）vs 性能（折线）”。
- 结论口径：区分“数据量大”与“负样本质量高”哪个更关键。
- 注：横轴为语义类名（如「WR+CD hard negative」）；**图例位于右下角并带背景框**。

### `fig6b_hard_negative_stats_combo_norm_alt`
- 作用：与 fig6 相同结构，纵柱为**相对样本量**（以最大计数归一化到 1），便于比较形状差异极大的负样本规模。
- 注：**图例位于右下角并带背景框**。

### `fig7_hit_ratio_grouped_alt`
- 作用：命中率（Hit ratio）两口径对比，Base / SFT / DPO(best) 分组柱状图。
- **In-pool hit（`candidate_match_rate`）**：抽取的最终推荐能模糊匹配到**某一候选**的样本比例（“推荐落在候选集内”）。
- **Top-1@candidate（`accuracy_candidates`）**：在候选已对齐的前提下，预测与真值在候选 ID/名称上是否一致（候选空间正确率，即常见意义上的 Top-1 命中）。
- 注：第三组「DPO (best)」为语义化名称；**图例右下角 + 背景框**。

---

## 2) 基于当前真实数据的关键结论（可写入论文）

- Base：`31.27%`，SFT：`35.93%`，SFT 相对 Base 提升 `+14.93%`。  
- 标准 DPO 超参网格（8 组）最优：`lr=1e-6, beta=0.1, cutoff=2048, warmup=0.25, epoch=4`，准确率 `36.73%`。  
- 负样本消融中 **仅 WR+CD 负样本**最优：`38.07%`；进一步结合高一致性正样本筛选后，当前最高结果达到 `38.20%`；**仅错长思维链**明显退化到 `26.60%`。  
- 新增 **CR+WD + short-CoT**（`eval_dpo_metrics_wrong_decision_short_cot.json`）准确率 `35.40%`，可与「仅 CR+WD」和「WR+CD + short-CoT」形成对照。  
- 难负样本规模并非越大越好：WR+CD 难负约 `2564` 条，但性能最高（优于若干 `6755` 条量级的设置）。  
- 性能-长度方面：Base 平均输出约 `756.74` tokens，SFT 约 `523.75`，仅 WR+CD 设置约 `491.35`，说明提升并非依赖“更长输出”。  
- **命中率（fig7）**：在同一套评测上，`candidate_match_rate`（入池命中）通常接近饱和；与 `accuracy_candidates`（Top-1）的差距可用来讨论“格式合规 vs 决策正确”。

> 注：以上结论均来自 `Reasoning_Eval/results` 真实文件，不包含虚构或外推。

---

## 3) LaTeX 段落（可直接粘贴）

```latex
\paragraph{Overall effectiveness.}
On the Amazon-Electronics benchmark, the base model achieves $31.27\%$ accuracy, while SFT improves it to $35.93\%$ (relative improvement: $+14.93\%$).
Within the standard DPO hyper-parameter grid (\texttt{8} runs), the best setting is
$\text{lr}=1\mathrm{e}{-6}$, $\beta=0.1$, $\text{cutoff}=2048$, $\text{warmup}=0.25$, $\text{epoch}=4$,
reaching $36.73\%$.
This indicates that preference optimization provides an additional but moderate gain over SFT under a controlled training recipe.

\paragraph{Ablation on hard-negative design.}
Ablation results reveal that negative-sample \emph{type} matters more than sample \emph{quantity}.
Using high-consistency positive samples with \textit{wrong\_reason} negatives yields the strongest score ($38.20\%$), outperforming
\textit{none\_reason} ($36.87\%$), \textit{wrong\_decision} ($36.87\%$), and \textit{short\_cot only} ($36.07\%$).
In contrast, \textit{wrong\_long\_cot only} degrades to $26.60\%$, suggesting that not all hard negatives provide constructive preference signals.

\paragraph{Quality--quantity trade-off of hard negatives.}
Although \textit{wrong\_reason} uses only $2564$ samples (vs. $6755$ for several other settings),
the WR+CD-only setting still delivers the strongest negative-ablation result ($38.07\%$), while positive filtering further improves the final score to $38.20\%$.
Hence, larger negative sets do not necessarily translate into better performance; informative and label-consistent negatives are more critical than raw data volume.

\paragraph{Performance--efficiency trade-off.}
Compared with the base model (average output length: $756.74$ tokens), SFT is both more accurate and shorter ($35.93\%$, $523.75$ tokens).
The strongest negative-ablation result (\textit{wrong\_reason}) reaches $38.07\%$ with $491.35$ average tokens; the final positive-filtered setting reaches $38.20\%$ with $494.83$ average tokens.
This places the method in a favorable accuracy--length region, showing that performance improvement is not obtained by simply generating longer responses.
```

## 2026-04-27 更新：统一图表生成与提升口径

- 当前图表由本目录脚本统一生成，统计文件对应关系见 `统计文件对应说明.md`。
- 论文正文不直接写 JSON 文件名或代码变量名；图表和正文均使用语义化实验名称。
- 所有性能提升统一采用相对提升百分比，计算公式为 `(新结果 - 对照结果) / 对照结果 × 100%`，不再使用“百分点”作为提升口径。
- 新增 `fig10_positive_filtering_effect_alt`，用于展示高一致性正样本筛选后样本量减少但候选级准确率略有提升的结果。

---

## 4) 写作建议（主文排序）

推荐主文叙事顺序：  
`fig1`（总提升）→ `fig4`（机制来源）→ `fig5`（长度稳健性）→ `fig3`（效率权衡）→ `fig7`（命中率：入池 vs Top-1）  
`fig2` / `fig2b`（超参）与 `fig6` / `fig6b`（难负样本规模与性能）作为补充（主文后半或附录）。

---

## 5) 与 `变量对应.md` 的衔接

论文正文优先使用 **`papers/变量对应.md`** 中的推荐英文表述（若你另有根目录副本，以实际路径为准）；本 README 中文与图中语义标签一致，便于中英文对照定稿。
# 2026-04-26 图表更新说明

当前论文图表由 `plot_paper_multi_evidence_altstyle.py` 统一生成，Cursor 生成的零散图表后续不再作为主入口维护。本轮更新已经把“WR+CD-priority mixed negatives”（过程错误优先混合负样本）加入以下图中：

- `fig4_ablation_barh_alt`：负样本类型消融图。
- `fig6_hard_negative_stats_combo_alt`：难负样本规模与性能联合图。
- `fig6b_hard_negative_stats_combo_norm_alt`：难负样本相对规模与性能联合图。
- `fig9_bucket_accuracy_support_selected_alt`：分桶准确率与样本支持度解释图。

实验结论是：过程错误优先混合负样本达到 6755 条，候选级准确率为 36.53%，没有超过 2564 条过程错误型负样本单独训练的 38.07%。因此图表分析应服务于“负样本质量优先于数量”的论证，而不是把组合实验描述为新的最优结果。
