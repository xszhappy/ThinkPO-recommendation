# papers 目录说明

该目录保存毕业论文写作、排版和审查相关材料。为避免 GitHub 仓库体积过大，Word、PDF、渲染检查目录和参考文献原文默认不提交；Markdown、脚本和 TeX 表格源文件可以提交。

## 当前核心文件

- `基于长思维链推理的兴趣预测_论文草稿.md`：论文正文源稿。
- `build_thesis_docx.py`：根据 Markdown 源稿生成 Word 文档。
- `generate_paper_tables.py`：生成论文表格图片或表格源文件。
- `tables_for_paper.tex`：论文表格 TeX 源文件。
- `变量对应.md`：代码变量、实验文件和论文术语之间的对应关系。
- `要点整理.md`：论文写作中的统一口径和重要注意事项。
- `要求整理.md`：用户提出的论文要求汇总。
- `待办事项1.md` 至 `待办事项4.md`：不同阶段的论文和实验待办。
- `基准模型引用与针对性修改.md`：基线模型引用和论文修改建议。
- `参考文献核验清单.md`：参考文献核验记录。
- `formula_conversion_check.md`、`formula_omml_check_20260427.md`：Word 公式转换检查记录。

## 构建 Word

```powershell
python papers/build_thesis_docx.py
```

生成的 `.docx` 文件不进入 Git，由本地保留。

## 维护规则

- 修改论文正文前，先确认 `变量对应.md` 和 `要点整理.md` 中的术语是否一致。
- 公式应通过 Word 公式结构写入，不使用公式截图。
- 新增实验结果后，应同步更新论文正文、表格、待办事项和根目录 `AGENT.md`。
- 参考文献编号应按正文首次引用顺序排序。
