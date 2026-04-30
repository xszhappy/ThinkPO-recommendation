# Word 公式检查记录（2026-04-27）

## 检查对象

- `papers/基于长思维链推理的兴趣预测_论文草稿.docx`

## 检查结论

- Word 文档中共检测到 103 个 `m:oMath` 公式块。
- 公式文本中裸 `_`、裸 `^`、LaTeX 反斜杠残留数量为 0。
- 公式结构中包含下标、上标、上下标、分式、下限和重音结构，说明公式已按 Word 原生 OMML 结构生成，而不是以普通文本或图片形式插入。
- 重点修复了正样本筛选部分公式，包括 `R_i^{1:3}`、`D_i`、`e_i^R`、`s_i^{pos}` 和 `D_pos^top` 等此前容易线性化显示的变量。

## 同步检查

- 论文正文未检测到 `eval_`、`top_positive`、`wrong_reason`、`wrong_decision`、`wrcd` 等代码化评测名。
- 论文正文未检测到 `Process-error`、`process-error`、`process error` 等不统一英文命名。
- 论文正文未检测到 `percentage points`、`absolute gain` 等与当前相对提升口径冲突的表达。

## 注意

artifact-tool 渲染 Word 原生公式时可能不显示公式内容，该现象不代表公式缺失。最终判断以 docx 内部 OMML 结构检查和 Microsoft Word/WPS 打开后的可编辑公式为准。
