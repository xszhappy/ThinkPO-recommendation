from __future__ import annotations

from pathlib import Path
from textwrap import wrap

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"


def zh(text: str) -> str:
    return text.encode("ascii").decode("unicode_escape")


def pick_cjk_font() -> font_manager.FontProperties:
    preferred = [
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in preferred:
        if Path(path).exists():
            return font_manager.FontProperties(fname=path)
    return font_manager.FontProperties()


def _cell_center(x_edges: list[float], col: int) -> float:
    return (x_edges[col] + x_edges[col + 1]) / 2.0


def _draw_wrapped_text(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    font: font_manager.FontProperties,
    fontsize: float,
    width: int,
    weight: str = "normal",
    color: str = "black",
    ha: str = "center",
):
    if len(text) > width:
        text = "\n".join(wrap(text, width=width, break_long_words=False))
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontproperties=font,
        fontweight=weight,
        color=color,
        linespacing=1.05,
    )


def draw_booktabs_table(
    filename: str,
    caption_prefix: str,
    caption: str,
    columns: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    *,
    highlight_cols: set[int] | None = None,
    best_cells: set[tuple[int, int]] | None = None,
    green_cells: set[tuple[int, int]] | None = None,
    group_headers: list[tuple[str, int, int]] | None = None,
    section_after: int | None = None,
):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font = pick_cjk_font()
    highlight_cols = highlight_cols or set()
    best_cells = best_cells or set()
    green_cells = green_cells or set()
    group_headers = group_headers or []

    fig_w = 8.8
    fig_h = 1.05 + 0.34 * len(rows) + (0.46 if group_headers else 0.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=280)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.015,
        0.965,
        f"{caption_prefix}: {caption}",
        ha="left",
        va="top",
        fontsize=13.4,
        fontproperties=font,
        fontweight="bold",
    )

    left, right = 0.018, 0.982
    table_top = 0.84
    group_h = 0.07 if group_headers else 0.0
    header_h = 0.084
    bottom_margin = 0.045
    row_h = min(0.074, (table_top - group_h - header_h - bottom_margin) / len(rows))
    x_edges = [left]
    total = sum(col_widths)
    for width in col_widths:
        x_edges.append(x_edges[-1] + (right - left) * width / total)

    y_group_bottom = table_top - group_h
    y_header_bottom = y_group_bottom - header_h
    table_bottom = y_header_bottom - row_h * len(rows)

    ax.plot([left, right], [table_top, table_top], color="black", lw=1.25)
    if group_headers:
        ax.plot([left, right], [y_group_bottom, y_group_bottom], color="black", lw=0.7)
        for label, start, end in group_headers:
            ax.text(
                (x_edges[start] + x_edges[end + 1]) / 2,
                table_top - group_h / 2,
                label,
                ha="center",
                va="center",
                fontsize=12.1,
                fontproperties=font,
                fontweight="bold",
            )
    ax.plot([left, right], [y_header_bottom, y_header_bottom], color="black", lw=0.85)
    ax.plot([left, right], [table_bottom, table_bottom], color="black", lw=1.25)

    if section_after is not None:
        y = y_header_bottom - row_h * section_after
        ax.plot([left, right], [y, y], color="black", lw=0.85)

    if group_headers:
        vertical_boundaries = [end + 1 for _, _, end in group_headers[:-1]]
    else:
        vertical_boundaries = [1, 3, 5]
    for boundary in vertical_boundaries:
        if 0 < boundary < len(columns):
            ax.plot(
                [x_edges[boundary], x_edges[boundary]],
                [table_top - 0.015, table_bottom],
                color="#333333",
                lw=0.55,
            )

    for col in highlight_cols:
        ax.add_patch(
            Rectangle(
                (x_edges[col], y_header_bottom - row_h * len(rows)),
                x_edges[col + 1] - x_edges[col],
                row_h * len(rows) + header_h * 0.86,
                facecolor="#e6e6e6",
                edgecolor="none",
                zorder=-1,
            )
        )

    header_y = y_group_bottom - header_h / 2
    for col, label in enumerate(columns):
        _draw_wrapped_text(
            ax,
            _cell_center(x_edges, col),
            header_y,
            label,
            font=font,
            fontsize=10.9,
            width=9,
            weight="bold",
        )

    for r, row in enumerate(rows):
        y = y_header_bottom - row_h * (r + 0.5)
        for c, value in enumerate(row):
            _draw_wrapped_text(
                ax,
                _cell_center(x_edges, c),
                y,
                value,
                font=font,
                fontsize=10.65,
                width=10 if c == 0 else 9,
                weight="bold" if (r, c) in best_cells else "normal",
                color="#008000" if (r, c) in green_cells else "black",
            )

    fig.savefig(OUT_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    draw_booktabs_table(
        "table5_1_overall_performance.png",
        zh(r"\u88685-1"),
        "不同方法的 HitRatio@1 与 ValidRatio 对比",
        [zh(r"\u65b9\u6cd5"), zh(r"\u7c7b\u578b"), "HitRatio@1", "ValidRatio", zh(r"\u76f8\u5bf9Base")],
        [
            ["Caser", zh(r"\u4f20\u7edf\u5e8f\u5217\u63a8\u8350"), "14.27", "100.00", "-54.37%"],
            ["GRU4Rec", zh(r"\u4f20\u7edf\u5e8f\u5217\u63a8\u8350"), "18.40", "100.00", "-41.16%"],
            ["SASRec", zh(r"\u4f20\u7edf\u5e8f\u5217\u63a8\u8350"), "17.60", "100.00", "-43.72%"],
            ["BERT4Rec", zh(r"\u4f20\u7edf\u5e8f\u5217\u63a8\u8350"), "16.20", "100.00", "-48.19%"],
            ["DeepSeek-R1", zh(r"\u5927\u8bed\u8a00\u6a21\u578b\u63a8\u8350"), "26.53", "98.00", "-15.16%"],
            ["RecSAVER", zh(r"\u5927\u8bed\u8a00\u6a21\u578b\u63a8\u8350"), "29.53", "98.33", "-5.56%"],
            ["TALLRec", zh(r"\u5927\u8bed\u8a00\u6a21\u578b\u63a8\u8350"), "33.13", "98.00", "+5.95%"],
            ["LLaRA", zh(r"\u5927\u8bed\u8a00\u6a21\u578b\u63a8\u8350"), "34.00", "99.87", "+8.73%"],
            [zh(r"BGE\u8bed\u4e49\u68c0\u7d22"), zh(r"\u8bed\u4e49\u68c0\u7d22\u57fa\u7ebf"), "35.20", "100.00", "+12.57%"],
            ["Qwen2.5-7B", zh(r"\u57fa\u7840\u6a21\u578b"), "31.27", "98.40", "0.00%"],
            ["SFT", zh(r"\u76d1\u7763\u5fae\u8c03"), "35.93", "99.33", "+14.90%"],
            [zh(r"\u6807\u51c6DPO"), zh(r"\u504f\u597d\u4f18\u5316"), "36.73", "99.40", "+17.46%"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578bDPO"), zh(r"\u504f\u597d\u4f18\u5316"), "38.07", "99.67", "+21.75%"],
            [zh(r"\u9ad8\u4e00\u81f4\u6027\u6b63\u6837\u672cDPO"), zh(r"\u6570\u636e\u7b5b\u9009+\u504f\u597d\u4f18\u5316"), "38.20", "99.53", "+22.16%"],
        ],
        [1.35, 1.35, 0.9, 0.9, 0.95],
        highlight_cols={4},
        best_cells={(13, 2), (13, 4)},
        green_cells={(6, 4), (7, 4), (8, 4), (10, 4), (11, 4), (12, 4), (13, 4)},
        group_headers=[("Method", 0, 1), ("Metrics", 2, 3), ("Improvement", 4, 4)],
        section_after=9,
    )
    draw_booktabs_table(
        "table5_2_negative_ablation.png",
        zh(r"\u88685-2"),
        zh(r"\u4e0d\u540c\u8d1f\u6837\u672c\u8bbe\u8ba1\u7684\u6d88\u878d\u7ed3\u679c"),
        [zh(r"\u8d1f\u6837\u672c\u8bbe\u8ba1"), "HitRatio@1", "ValidRatio", "Avg. Len.", zh(r"\u76f8\u5bf9SFT")],
        [
            [zh(r"\u9519\u8bef\u957f\u94fe"), "26.60", "98.40", "485.80", "-25.97%"],
            [zh(r"\u77ed\u94fe"), "36.07", "99.67", "534.90", "+0.37%"],
            [zh(r"\u65e0\u63a8\u7406"), "36.87", "99.40", "530.66", "+2.60%"],
            [zh(r"\u51b3\u7b56\u9519\u8bef\u578b"), "36.87", "96.27", "517.66", "+2.60%"],
            [zh(r"\u51b3\u7b56\u9519\u8bef\u578b+\u77ed\u94fe"), "35.40", "99.60", "533.01", "-1.48%"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578b+\u77ed\u94fe"), "36.47", "99.80", "529.72", "+1.48%"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u4f18\u5148\u6df7\u5408"), "36.53", "98.73", "506.55", "+1.67%"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578b"), "38.07", "99.67", "491.35", "+5.94%"],
        ],
        [1.55, 0.8, 0.8, 0.9, 0.95],
        highlight_cols={4},
        best_cells={(7, 1), (5, 2), (7, 3), (7, 4)},
        green_cells={(1, 4), (2, 4), (3, 4), (5, 4), (6, 4), (7, 4)},
        group_headers=[("Negative Design", 0, 0), ("Metrics", 1, 3), ("Improvement", 4, 4)],
    )
    draw_booktabs_table(
        "table5_3_cross_dataset_validation.png",
        zh(r"\u88685-3"),
        "Home & Kitchen 跨类目验证结果",
        [zh(r"\u6570\u636e\u96c6"), zh(r"\u65b9\u6cd5"), "HitRatio@1", "ValidRatio", "Avg. Len.", zh(r"\u76f8\u5bf9Base")],
        [
            ["Electronics", "Qwen2.5-7B", "31.27", "98.40", "756.74", "0.00%"],
            ["Electronics", "SFT", "35.93", "99.33", "523.75", "+14.90%"],
            ["Electronics", zh(r"\u6700\u4f18DPO"), "38.20", "99.53", "494.83", "+22.16%"],
            ["Home&Kitchen", "Qwen2.5-7B", "26.87", "99.73", "662.90", "0.00%"],
            ["Home&Kitchen", "SFT", "29.13", "100.00", "439.55", "+8.44%"],
            ["Home&Kitchen", zh(r"\u6700\u4f18DPO"), "31.07", "100.00", "439.30", "+15.63%"],
        ],
        [1.45, 1.0, 0.85, 0.85, 0.85, 0.95],
        highlight_cols={5},
        best_cells={(2, 2), (2, 5), (5, 2), (5, 5)},
        green_cells={(1, 5), (2, 5), (4, 5), (5, 5)},
        group_headers=[("Dataset / Method", 0, 1), ("Metrics", 2, 4), ("Improvement", 5, 5)],
        section_after=3,
    )


if __name__ == "__main__":
    main()
