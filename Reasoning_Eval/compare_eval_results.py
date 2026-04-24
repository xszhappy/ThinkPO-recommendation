"""
汇总并对比 Base / SFT / DPO 在测试集上的评估结果，生成表格与图表。
依赖：matplotlib（pip install matplotlib）
用法：
  python compare_eval_results.py
  python compare_eval_results.py --base_metrics ./results/eval_base_metrics.json --sft_metrics ./results/eval_sft_metrics.json --dpo_metrics ./results/eval_dpo_metrics.json
  python compare_eval_results.py --output_dir ./comparison --save_table comparison_table.csv
"""
import os
import json
import argparse
from typing import Dict, List, Any, Optional

# 可选：无 matplotlib 时仅打印表格，不画图
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# 用于展示的指标名（键 -> 显示名）
METRIC_LABELS = {
    "simple_accuracy": "简单准确率",
    "recall": "召回率",
    "candidate_match_rate": "候选匹配率",
    "accuracy_candidates": "候选正确率",
    "direct_fuzzy_accuracy": "直接模糊正确率",
}

# 用于图表的指标（百分比形式）
CHART_METRICS = [
    "simple_accuracy",
    "recall",
    "candidate_match_rate",
    "accuracy_candidates",
    "direct_fuzzy_accuracy",
]


def load_metrics(path: str) -> Optional[Dict[str, Any]]:
    """加载单份 metrics JSON，不存在或格式错误则返回 None。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def collect_all_metrics(
    base_metrics_path: str,
    sft_metrics_path: str,
    dpo_metrics_path: str,
) -> Dict[str, Dict[str, Any]]:
    """收集各模型指标，键为模型名（Base / SFT / DPO）。"""
    result = {}
    if base_metrics_path:
        m = load_metrics(base_metrics_path)
        if m is not None:
            result["Base"] = m
    if sft_metrics_path:
        m = load_metrics(sft_metrics_path)
        if m is not None:
            result["SFT"] = m
    if dpo_metrics_path:
        m = load_metrics(dpo_metrics_path)
        if m is not None:
            result["DPO"] = m
    return result


def print_comparison_table(metrics_by_model: Dict[str, Dict[str, Any]]) -> None:
    """在终端打印 Markdown 风格对比表。"""
    if not metrics_by_model:
        print("没有可用的评估结果。")
        return

    models = list(metrics_by_model.keys())
    # 表头：指标 | Base | SFT | DPO
    headers = ["指标", "num_samples"] + models
    rows = []

    # 样本数（取第一个模型的，一般一致）
    first = next(iter(metrics_by_model.values()))
    n_samples = first.get("num_samples", "-")
    n_candidates = first.get("num_samples_with_candidates", "-")
    rows.append(("样本总数", n_samples, *[metrics_by_model[m].get("num_samples", "-") for m in models]))
    rows.append(("含候选池样本数", n_candidates, *[metrics_by_model[m].get("num_samples_with_candidates", "-") for m in models]))

    for key in CHART_METRICS:
        if key not in first:
            continue
        label = METRIC_LABELS.get(key, key)
        row_vals = []
        for m in models:
            v = metrics_by_model[m].get(key)
            if v is None:
                row_vals.append("-")
            elif isinstance(v, (int, float)):
                row_vals.append(f"{v * 100:.2f}%")
            else:
                row_vals.append(str(v))
        rows.append((label, "-", *row_vals))

    # 打印
    col_widths = [max(len(str(x)) for x in col) for col in zip(*rows)]
    col_widths[0] = max(col_widths[0], 14)
    header_line = "| " + " | ".join(["指标".ljust(col_widths[0]), "num_samples".ljust(col_widths[1])] + [m.ljust(col_widths[2 + i]) for i, m in enumerate(models)]) + " |"
    sep_line = "|" + "|".join(["-" * (w + 2) for w in col_widths]) + "|"
    print("\n" + "=" * len(header_line))
    print("评估结果对比表")
    print("=" * len(header_line))
    print(header_line)
    print(sep_line)
    for r in rows:
        print("| " + " | ".join([str(r[0]).ljust(col_widths[0]), str(r[1]).ljust(col_widths[1])] + [str(r[2 + i]).ljust(col_widths[2 + i]) for i in range(len(models))]) + " |")
    print("=" * len(header_line) + "\n")


def save_table_csv(
    metrics_by_model: Dict[str, Dict[str, Any]],
    path: str,
) -> None:
    """将对比表保存为 CSV。"""
    if not metrics_by_model:
        return
    models = list(metrics_by_model.keys())
    lines = ["metric,description," + ",".join(models)]
    first = next(iter(metrics_by_model.values()))
    lines.append(f"num_samples,样本总数," + ",".join(str(metrics_by_model[m].get("num_samples", "")) for m in models))
    lines.append(f"num_samples_with_candidates,含候选池样本数," + ",".join(str(metrics_by_model[m].get("num_samples_with_candidates", "")) for m in models))
    for key in CHART_METRICS:
        if key not in first:
            continue
        label = METRIC_LABELS.get(key, key)
        vals = []
        for m in models:
            v = metrics_by_model[m].get(key)
            vals.append(f"{v * 100:.2f}" if isinstance(v, (int, float)) else "")
        lines.append(f"{key},{label}," + ",".join(vals))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[保存] 对比表 CSV: {path}")


def plot_bar_charts(
    metrics_by_model: Dict[str, Dict[str, Any]],
    output_path: str,
    figsize_per_metric: tuple = (6, 3.5),
) -> None:
    """绘制各指标柱状图并保存。"""
    if not HAS_MATPLOTLIB or not metrics_by_model:
        if not HAS_MATPLOTLIB:
            print("未安装 matplotlib，跳过图表生成。可运行: pip install matplotlib")
        return

    models = list(metrics_by_model.keys())
    n_metrics = len(CHART_METRICS)
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize_per_metric[0] * n_cols, figsize_per_metric[1] * n_rows))
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = ["#2ecc71", "#3498db", "#9b59b6"][:len(models)]
    x = range(len(models))
    width = 0.6

    for i, key in enumerate(CHART_METRICS):
        ax = axes[i]
        vals = []
        for m in models:
            v = metrics_by_model[m].get(key)
            vals.append(v * 100.0 if isinstance(v, (int, float)) else 0.0)
        bars = ax.bar(x, vals, width, color=colors[:len(models)])
        ax.set_ylabel("百分比 (%)")
        ax.set_title(METRIC_LABELS.get(key, key))
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 105)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    for j in range(len(CHART_METRICS), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[保存] 对比图表: {output_path}")


def save_summary_json(
    metrics_by_model: Dict[str, Dict[str, Any]],
    path: str,
) -> None:
    """将完整对比数据保存为 JSON。"""
    if not metrics_by_model:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics_by_model, f, ensure_ascii=False, indent=2)
    print(f"[保存] 对比数据 JSON: {path}")


def main():
    parser = argparse.ArgumentParser(description="对比 Base / SFT / DPO 评估结果并生成表格与图表")
    parser.add_argument(
        "--base_metrics",
        type=str,
        default="./results/eval_base_metrics.json",
        help="Base 模型评估指标 JSON 路径",
    )
    parser.add_argument(
        "--sft_metrics",
        type=str,
        default="./results/eval_sft_metrics.json",
        help="SFT 模型评估指标 JSON 路径",
    )
    parser.add_argument(
        "--dpo_metrics",
        type=str,
        default="./results/eval_dpo_metrics.json",
        help="DPO 模型评估指标 JSON 路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="图表与汇总文件输出目录（默认当前目录）",
    )
    parser.add_argument(
        "--save_table",
        type=str,
        default="",
        help="保存对比表 CSV 的路径，例如 comparison_table.csv",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="保存完整对比数据 JSON 的路径",
    )
    parser.add_argument(
        "--chart",
        type=str,
        default="compare_eval_charts.png",
        help="对比柱状图输出路径，空字符串表示不生成图表",
    )
    args = parser.parse_args()

    metrics_by_model = collect_all_metrics(
        args.base_metrics,
        args.sft_metrics,
        args.dpo_metrics,
    )

    if not metrics_by_model:
        print("未找到任何有效的 metrics 文件，请检查路径：")
        print(f"  --base_metrics {args.base_metrics}")
        print(f"  --sft_metrics {args.sft_metrics}")
        print(f"  --dpo_metrics {args.dpo_metrics}")
        return

    print(f"已加载 {len(metrics_by_model)} 个模型的评估结果: {list(metrics_by_model.keys())}")

    print_comparison_table(metrics_by_model)

    out_dir = args.output_dir
    if args.save_table:
        path = os.path.join(out_dir, args.save_table) if out_dir else args.save_table
        save_table_csv(metrics_by_model, path)
    if args.save_json:
        path = os.path.join(out_dir, args.save_json) if out_dir else args.save_json
        save_summary_json(metrics_by_model, path)
    if args.chart:
        path = os.path.join(out_dir, args.chart) if out_dir else args.chart
        plot_bar_charts(metrics_by_model, path)


if __name__ == "__main__":
    main()
