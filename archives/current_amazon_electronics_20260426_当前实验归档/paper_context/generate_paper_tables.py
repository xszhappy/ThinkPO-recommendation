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
    row_h = 0.074
    group_h = 0.07 if group_headers else 0.0
    header_h = 0.084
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
        zh(r"\u4e0d\u540c\u65b9\u6cd5\u7684\u5019\u9009\u7ea7\u51c6\u786e\u7387\u5bf9\u6bd4"),
        [zh(r"\u65b9\u6cd5"), zh(r"\u7c7b\u578b"), "Acc.", "Improv.", zh(r"\u6b63\u786e\u6570")],
        [
            ["SASRec", zh(r"\u5e8f\u5217ID\u57fa\u7ebf"), "13.20", "-18.07", "198/1500"],
            ["BERT4Rec", zh(r"\u5e8f\u5217ID\u57fa\u7ebf"), "16.20", "-15.07", "243/1500"],
            [zh(r"BGE\u8bed\u4e49\u68c0\u7d22"), zh(r"\u8bed\u4e49\u68c0\u7d22\u57fa\u7ebf"), "35.20", "+3.93", "528/1500"],
            ["Base", zh(r"\u672a\u5fae\u8c03\u6a21\u578b"), "31.27", "0.00", "469/1500"],
            ["SFT", zh(r"\u76d1\u7763\u5fae\u8c03"), "35.93", "+4.66", "539/1500"],
            [zh(r"\u6807\u51c6DPO"), zh(r"\u504f\u597d\u4f18\u5316"), "36.73", "+5.46", "551/1500"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578bDPO"), zh(r"\u504f\u597d\u4f18\u5316"), "38.07", "+6.80", "571/1500"],
        ],
        [1.45, 1.30, 0.82, 0.95, 1.0],
        highlight_cols={3},
        best_cells={(6, 2), (6, 3), (6, 4)},
        green_cells={(2, 3), (4, 3), (5, 3), (6, 3)},
        group_headers=[("Method", 0, 1), ("Accuracy", 2, 3), ("Support", 4, 4)],
        section_after=3,
    )
    draw_booktabs_table(
        "table5_2_negative_ablation.png",
        zh(r"\u88685-2"),
        zh(r"\u4e0d\u540c\u8d1f\u6837\u672c\u8bbe\u8ba1\u7684\u6d88\u878d\u7ed3\u679c"),
        [zh(r"\u8d1f\u6837\u672c\u8bbe\u8ba1"), "Acc.", "HR", "Avg. Len.", zh(r"\u0394 vs SFT")],
        [
            [zh(r"\u9519\u8bef\u957f\u94fe"), "26.60", "98.40", "485.80", "-9.33"],
            [zh(r"\u77ed\u94fe"), "36.07", "99.67", "534.90", "+0.14"],
            [zh(r"\u65e0\u63a8\u7406"), "36.87", "99.40", "530.66", "+0.94"],
            [zh(r"\u51b3\u7b56\u9519\u8bef\u578b"), "36.87", "96.27", "517.66", "+0.94"],
            [zh(r"\u51b3\u7b56\u9519\u8bef\u578b+\u77ed\u94fe"), "35.40", "99.60", "533.01", "-0.53"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578b+\u77ed\u94fe"), "36.47", "99.80", "529.72", "+0.54"],
            [zh(r"\u8986\u76d6\u5f0f\u7ec4\u5408"), "36.53", "98.73", "506.55", "+0.60"],
            [zh(r"\u8fc7\u7a0b\u9519\u8bef\u578b"), "38.07", "99.67", "491.35", "+2.14"],
        ],
        [1.55, 0.8, 0.8, 0.9, 0.95],
        highlight_cols={4},
        best_cells={(7, 1), (5, 2), (7, 3), (7, 4)},
        green_cells={(1, 4), (2, 4), (3, 4), (5, 4), (6, 4), (7, 4)},
        group_headers=[("Negative Design", 0, 0), ("Metrics", 1, 3), ("Improvement", 4, 4)],
    )


if __name__ == "__main__":
    main()
