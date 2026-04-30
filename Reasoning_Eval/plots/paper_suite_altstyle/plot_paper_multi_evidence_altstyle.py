import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "results"))
PLOTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "paper_suite_altstyle"))

ACC_KEYS = ["accuracy_candidates", "simple_accuracy", "direct_fuzzy_accuracy"]


@dataclass
class RunMetric:
    name: str
    path: str
    acc: float
    avg_tokens: float
    payload: Dict


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_accuracy(d: Dict) -> Optional[float]:
    for k in ACC_KEYS:
        v = d.get(k, None)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _pick_hit_pair(d: Dict) -> Tuple[float, float]:
    """In-pool hit (candidate_match_rate) and Top-1 in candidate space (accuracy_candidates)."""
    hr = d.get("candidate_match_rate", None)
    a1 = d.get("accuracy_candidates", None)
    if not isinstance(hr, (int, float)):
        hr = 0.0
    if not isinstance(a1, (int, float)):
        a1 = 0.0
    return float(hr), float(a1)


def _count_json_items(path: str) -> int:
    if not os.path.exists(path):
        return 0
    d = _load_json(path)
    if isinstance(d, dict):
        return len(d)
    if isinstance(d, list):
        return len(d)
    return 0


def _collect_key_metrics(results_dir: str) -> Tuple[RunMetric, RunMetric, List[RunMetric]]:
    base_path = os.path.join(results_dir, "eval_base_metrics.json")
    sft_path = os.path.join(results_dir, "eval_sft_metrics.json")
    base_payload = _load_json(base_path)
    sft_payload = _load_json(sft_path)

    base = RunMetric(
        name="Base",
        path=base_path,
        acc=_pick_accuracy(base_payload) or 0.0,
        avg_tokens=float(base_payload.get("avg_output_tokens", 0.0)),
        payload=base_payload,
    )
    sft = RunMetric(
        name="SFT",
        path=sft_path,
        acc=_pick_accuracy(sft_payload) or 0.0,
        avg_tokens=float(sft_payload.get("avg_output_tokens", 0.0)),
        payload=sft_payload,
    )

    dpo_runs: List[RunMetric] = []
    for fn in sorted(os.listdir(results_dir)):
        if not (fn.startswith("eval_dpo_metrics_") and fn.endswith(".json")):
            continue
        path = os.path.join(results_dir, fn)
        payload = _load_json(path)
        acc = _pick_accuracy(payload)
        if acc is None:
            continue
        dpo_runs.append(
            RunMetric(
                name=fn.replace("eval_dpo_metrics_", "").replace(".json", ""),
                path=path,
                acc=acc,
                avg_tokens=float(payload.get("avg_output_tokens", 0.0)),
                payload=payload,
            )
        )
    return base, sft, dpo_runs


def _set_alt_style() -> None:
    # Deliberately different from existing scripts: serif + softer palette.
    # Unified publication-friendly typography.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.facecolor": "#fbfbfd",
            "figure.facecolor": "white",
            "grid.color": "#d7d9e0",
            "grid.linestyle": ":",
            "grid.linewidth": 0.8,
        }
    )


def _save(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout(pad=1.0)
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_stage_progress(base: RunMetric, sft: RunMetric, dpo_runs: List[RunMetric], out_dir: str) -> None:
    best = max(dpo_runs, key=lambda x: x.acc)
    names = ["Base", "SFT", f"DPO (best)\n{_dpo_metrics_stem_display(best.name)}"]
    vals = [base.acc * 100, sft.acc * 100, best.acc * 100]
    colors = ["#7b88a8", "#5fa8d3", "#2b9348"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, edgecolor="#2f2f2f", linewidth=0.6)
    ax.set_yticks(y, names)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Stage-wise Performance Progression")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    # Add right-side padding so value labels don't touch the border.
    ax.margins(x=0.12)

    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.2f}", va="center", ha="left")

    rel_sft = (vals[1] - vals[0]) / vals[0] * 100.0 if vals[0] else 0.0
    rel_dpo = (vals[2] - vals[1]) / vals[1] * 100.0 if vals[1] else 0.0
    # Put relative improvements on the corresponding bars for readability.
    ax.text(
        vals[1] - 0.35,
        1,
        f"+SFT: {rel_sft:+.2f}%",
        va="center",
        ha="right",
        fontsize=10,
        color="white",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="black", alpha=0.25)],
    )
    ax.text(
        vals[2] - 0.35,
        2,
        f"+DPO: {rel_dpo:+.2f}%",
        va="center",
        ha="right",
        fontsize=10,
        color="white",
        path_effects=[patheffects.withStroke(linewidth=2, foreground="black", alpha=0.25)],
    )
    _save(fig, out_dir, "fig1_stage_progression_alt")


def _parse_hparam_name(name: str) -> Optional[Tuple[str, str, str, str, str]]:
    # eval_dpo_metrics_<lr>_<beta>_<cutoff>_<warmup>_<epoch>.json
    m = re.match(
        r"^(?P<lr>[^_]+)_(?P<beta>[^_]+)_(?P<cutoff>[^_]+)_(?P<warmup>[^_]+)_(?P<epoch>\d+)$",
        name,
    )
    if not m:
        return None
    return m.group("lr"), m.group("beta"), m.group("cutoff"), m.group("warmup"), m.group("epoch")


def _dpo_metrics_stem_display(stem: str, *, compact: bool = False) -> str:
    """
    Turn eval_dpo_metrics_<stem>.json filename stem into a short, non-code-centric label.
    compact: shorter string for dense annotations (e.g. Pareto).
    """
    parsed = _parse_hparam_name(stem)
    if parsed is not None:
        lr, beta, cutoff, warmup, epoch = parsed
        if compact:
            return f"lr={lr}, beta={beta}, ep={epoch}"
        return f"Hyperparam grid (lr={lr}, beta={beta}, cutoff={cutoff}, warmup={warmup}, epochs={epoch})"

    known_long: Dict[str, str] = {
        "only_wrong_reason": "WR+CD negatives only",
        "only_wrong_decision": "CR+WD negatives only",
        "wrong_decision_short_cot": "CR+WD + short-CoT negative",
        "wrcd": "WR+CD + short-CoT negative",
        "2wrcd": "WR+CD + short-CoT negative (variant)",
        "wrcd_crwd": "WR+CD-priority mixed negatives",
        "top_positive_wrcd_negative": "Top-positive + WR+CD",
        "none_reason": "No-reasoning negative only",
        "none_reason_1ep": "No-reasoning negative only (1 epoch)",
        "1epoch_full": "Single-epoch full training run",
        "1epoch_sft": "After one SFT epoch",
        "2epoch_sft_2dpo": "Two SFT epochs + two DPO stages",
    }
    known_short: Dict[str, str] = {
        "only_wrong_reason": "WR+CD only",
        "only_wrong_decision": "CR+WD only",
        "wrong_decision_short_cot": "CR+WD + short",
        "wrcd": "WR+CD + short",
        "2wrcd": "WR+CD + short (var.)",
        "wrcd_crwd": "WR+CD-priority mix",
        "top_positive_wrcd_negative": "Top-positive + WR+CD",
        "none_reason": "No-reasoning only",
        "none_reason_1ep": "No-reasoning (1 ep)",
        "1epoch_full": "1-epoch full",
        "1epoch_sft": "1-epoch SFT",
        "2epoch_sft_2dpo": "2×SFT + 2×DPO",
    }
    if stem in known_long:
        return known_short[stem] if compact else known_long[stem]
    # Fallback: readable phrase from snake_case
    return stem.replace("_", " ")


def _hard_negative_category_display(key: str) -> str:
    """Axis label for hard-negative category keys used in fig6."""
    m = {
        "short_cot": "Short-CoT negative",
        "wrong_long_cot": "Wrong-long-CoT negative",
        "wrong_reason": "WR+CD hard negative",
        "wrong_decision": "CR+WD hard negative",
        "wrcd_crwd_mix": "WR+CD-priority mix",
        "none_reason": "No-reasoning negative",
    }
    return m.get(key, key.replace("_", " "))


def _plot_hparam_heatmap(dpo_runs: List[RunMetric], out_dir: str) -> None:
    parsed = []
    for run in dpo_runs:
        p = _parse_hparam_name(run.name)
        if p is None:
            continue
        lr, beta, cutoff, warmup, epoch = p
        parsed.append((lr, beta, cutoff, warmup, epoch, run.acc * 100))
    if not parsed:
        return

    # Focus on common slice (2048, 0.25, 4); fallback to global max aggregation.
    target = [(lr, beta, v) for lr, beta, c, w, e, v in parsed if c == "2048" and w == "0.25" and e == "4"]
    if not target:
        agg: Dict[Tuple[str, str], float] = {}
        for lr, beta, c, w, e, v in parsed:
            agg[(lr, beta)] = max(v, agg.get((lr, beta), -1e9))
        target = [(lr, beta, v) for (lr, beta), v in agg.items()]

    lrs = sorted({x[0] for x in target}, key=lambda s: float(s.replace("e-", "e-")))
    betas = sorted({x[1] for x in target}, key=float)
    mat = np.full((len(betas), len(lrs)), np.nan)
    for lr, beta, v in target:
        i = betas.index(beta)
        j = lrs.index(lr)
        mat[i, j] = v

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(mat, cmap="cividis", aspect="auto")
    ax.set_xticks(np.arange(len(lrs)), labels=lrs, rotation=20)
    ax.set_yticks(np.arange(len(betas)), labels=betas)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Beta")
    ax.set_title("DPO Hyperparameter Accuracy Heatmap")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Accuracy (%)")
    _save(fig, out_dir, "fig2_hparam_heatmap_alt")


def _plot_hparam_main_effects(dpo_runs: List[RunMetric], out_dir: str) -> None:
    parsed = []
    for run in dpo_runs:
        p = _parse_hparam_name(run.name)
        if p is None:
            continue
        lr, beta, cutoff, warmup, epoch = p
        parsed.append(
            {
                "lr": lr,
                "beta": beta,
                "cutoff": cutoff,
                "warmup": warmup,
                "epoch": epoch,
                "acc": run.acc * 100,
            }
        )
    if not parsed:
        return

    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2))
    axes = axes.flatten()
    params = ["lr", "beta", "cutoff", "warmup", "epoch"]
    target_cfg = {
        "lr": "1e-6",
        "beta": "0.1",
        "cutoff": "2048",
        "warmup": "0.25",
        "epoch": "4",
    }
    palette = {
        "lr": "#577590",
        "beta": "#43aa8b",
        "cutoff": "#90be6d",
        "warmup": "#f9c74f",
        "epoch": "#f9844a",
    }
    rng = np.random.default_rng(1958)

    for ax, p_name in zip(axes, params):
        # Keep numeric ordering where possible.
        def _sort_key(v: str):
            try:
                return float(v)
            except Exception:
                return v

        # Controlled (one-factor-at-a-time) slice:
        # keep all other params fixed at selected config, vary only current param.
        controlled = []
        for r in parsed:
            ok = True
            for q in params:
                if q == p_name:
                    continue
                if str(r[q]) != str(target_cfg[q]):
                    ok = False
                    break
            if ok:
                controlled.append(r)

        # Fallback when controlled slice is empty: use global (confounded) view.
        source = controlled if controlled else parsed
        vals = sorted({r[p_name] for r in source}, key=_sort_key)
        x_pos = np.arange(len(vals))
        by_val = {v: [r["acc"] for r in source if r[p_name] == v] for v in vals}
        means = [float(np.mean(by_val[v])) for v in vals]

        # Highlight the target (paper-selected) parameter value.
        target_v = target_cfg.get(p_name, None)
        target_idx = vals.index(target_v) if target_v in vals else None
        if target_idx is not None:
            ax.axvspan(target_idx - 0.45, target_idx + 0.45, color="#ffd166", alpha=0.25, zorder=0)

        for i, v in enumerate(vals):
            ys = np.array(by_val[v], dtype=float)
            jitter = rng.uniform(-0.12, 0.12, size=len(ys))
            ax.scatter(
                np.full_like(ys, i, dtype=float) + jitter,
                ys,
                s=24,
                alpha=0.7,
                color=palette[p_name],
                edgecolors="white",
                linewidths=0.4,
            )

        ax.plot(x_pos, means, color="#1f2937", linewidth=1.4, marker="o", markersize=4.5, label="mean")

        # Add explicit marker for target config mean.
        if target_idx is not None:
            target_mean = means[target_idx]
            ax.scatter(
                [target_idx],
                [target_mean],
                marker="*",
                s=120,
                color="#d00000",
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )
            ax.annotate(
                f"selected={target_v}\nmean={target_mean:.2f}",
                xy=(target_idx, target_mean),
                xytext=(10, -14),
                textcoords="offset points",
                fontsize=8.5,
                color="#7a0000",
            )

        ax.set_xticks(x_pos, vals, rotation=20 if p_name in {"lr", "warmup"} else 0)
        ax.set_ylabel("Accuracy (%)")
        if controlled:
            ax.set_title(f"Effect of {p_name} (others fixed)")
        else:
            ax.set_title(f"Effect of {p_name} (global/confounded)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)

    # Hide the extra subplot cell.
    axes[-1].axis("off")
    # Add a compact headline to reinforce chosen configuration.
    cfg_text = "Selected config: lr=1e-6, beta=0.1, cutoff=2048, warmup=0.25, epoch=4"
    fig.suptitle(f"Controlled Hyperparameter Effect View\n{cfg_text}", y=1.03, fontsize=13)
    _save(fig, out_dir, "fig2b_hparam_main_effects_alt")


def _pareto_front(points: List[Tuple[float, float]]) -> List[int]:
    # Maximize accuracy, minimize tokens.
    idxs = list(range(len(points)))
    idxs.sort(key=lambda i: points[i][1])  # ascending tokens
    front = []
    best_acc = -1e18
    for i in idxs:
        acc, tok = points[i]
        if acc > best_acc:
            front.append(i)
            best_acc = acc
    return front


def _plot_pareto(base: RunMetric, sft: RunMetric, dpo_runs: List[RunMetric], out_dir: str) -> None:
    names = [base.name, sft.name] + [
        f"DPO: {_dpo_metrics_stem_display(r.name, compact=True)}" for r in dpo_runs
    ]
    points = [(base.acc * 100, base.avg_tokens), (sft.acc * 100, sft.avg_tokens)] + [
        (r.acc * 100, r.avg_tokens) for r in dpo_runs
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    # DPO cloud
    if dpo_runs:
        xs = [r.acc * 100 for r in dpo_runs]
        ys = [r.avg_tokens for r in dpo_runs]
        ax.scatter(xs, ys, s=42, c="#577590", alpha=0.65, edgecolors="white", linewidths=0.5, label="DPO runs")
    ax.scatter([base.acc * 100], [base.avg_tokens], s=70, marker="s", c="#bc4749", label="Base")
    ax.scatter([sft.acc * 100], [sft.avg_tokens], s=70, marker="^", c="#219ebc", label="SFT")

    front_idx = _pareto_front(points)
    front_pts = [points[i] for i in front_idx]
    front_pts.sort(key=lambda x: x[1])
    ax.plot([p[0] for p in front_pts], [p[1] for p in front_pts], color="#f8961e", linewidth=1.6, label="Pareto front")

    best_i = int(np.argmax([p[0] for p in points]))
    # Add padding so labels don't touch borders.
    ax.margins(x=0.14, y=0.10)
    x_max = max(p[0] for p in points)
    x_min = min(p[0] for p in points)
    x_span = max(1e-6, x_max - x_min)
    y_max = max(p[1] for p in points)
    y_min = min(p[1] for p in points)
    y_span = max(1e-6, y_max - y_min)

    for i in [0, 1, best_i]:
        x, y = points[i]
        # If point is close to the right border, place label to the left.
        if x > x_max - 0.08 * x_span:
            offset = (-70, 16)
            ha = "right"
        else:
            offset = (8, 16)
            ha = "left"
        # Place best-DPO label lower to reduce overlap in crowded top-right area.
        if i == best_i:
            offset = (offset[0], -18)
        # If point is near top border, nudge label downward.
        elif y > y_max - 0.10 * y_span:
            offset = (offset[0], -12)
        ax.annotate(
            names[i],
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
            arrowprops=dict(arrowstyle="-", color="#4b5563", lw=0.9, shrinkA=0, shrinkB=0),
            annotation_clip=True,
            clip_on=True,
        )

    ax.set_xlabel("Accuracy (%)")
    ax.set_ylabel("Average Output Tokens")
    ax.set_title("Accuracy-Length Trade-off (Pareto View)")
    ax.grid(True)
    ax.legend(frameon=False, loc="best")
    _save(fig, out_dir, "fig3_pareto_accuracy_tokens_alt")


def _plot_ablation(results_dir: str, out_dir: str) -> None:
    candidates = {
        "Short-CoT negative only": "eval_dpo_ablation_metrics_short_only.json",
        "Wrong-long-CoT negative only": "eval_dpo_ablation_metrics_wrong_only.json",
        "No-reasoning negative": "eval_dpo_metrics_none_reason.json",
        "WR+CD negative only": "eval_dpo_metrics_only_wrong_reason.json",
        "CR+WD negative only": "eval_dpo_metrics_only_wrong_decision.json",
        "CR+WD + short-CoT": "eval_dpo_metrics_wrong_decision_short_cot.json",
        "WR+CD + short-CoT": "eval_dpo_metrics_wrcd.json",
        "WR+CD + short-CoT (variant)": "eval_dpo_metrics_2wrcd.json",
        "WR+CD-priority mix": "eval_dpo_metrics_wrcd_crwd.json",
    }
    rows = []
    for label, fn in candidates.items():
        p = os.path.join(results_dir, fn)
        if not os.path.exists(p):
            continue
        d = _load_json(p)
        acc = _pick_accuracy(d)
        if acc is None:
            continue
        rows.append((label, acc * 100))
    if not rows:
        return

    rows.sort(key=lambda x: x[1])
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#adb5bd"] * len(rows)
    if labels:
        colors[int(np.argmax(vals))] = "#2b9348"

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, edgecolor="#2f2f2f", linewidth=0.6)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Negative Sample Ablation Comparison")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    # Add right-side padding to avoid labels touching border.
    ax.margins(x=0.14)
    x_right = ax.get_xlim()[1]
    for i, v in enumerate(vals):
        # If outside label would be too close to right edge, place inside bar.
        if v + 0.25 > x_right - 0.2:
            ax.text(
                v - 0.2,
                i,
                f"{v:.2f}",
                va="center",
                ha="right",
                fontsize=9,
                color="white",
                path_effects=[patheffects.withStroke(linewidth=2, foreground="black", alpha=0.25)],
            )
        else:
            ax.text(v + 0.15, i, f"{v:.2f}", va="center", ha="left", fontsize=9)
    _save(fig, out_dir, "fig4_ablation_barh_alt")


def _parse_bucket_center(bucket: str) -> Optional[float]:
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(bucket))
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return (a + b) / 2.0


def _load_results_correct_by_index(path: str) -> Dict[int, bool]:
    rows = _load_json(path)
    out: Dict[int, bool] = {}
    if not isinstance(rows, list):
        return out
    for r in rows:
        if not isinstance(r, dict):
            continue
        idx = r.get("index", None)
        ok = r.get("is_pair_correct", None)
        if isinstance(idx, int) and isinstance(ok, bool):
            out[idx] = ok
    return out


def _load_results_output_len_by_index(path: str) -> Dict[int, int]:
    rows = _load_json(path)
    out: Dict[int, int] = {}
    if not isinstance(rows, list):
        return out
    for r in rows:
        if not isinstance(r, dict):
            continue
        idx = r.get("index", None)
        tlen = r.get("output_tokens_len", None)
        if isinstance(idx, int) and isinstance(tlen, int):
            out[idx] = tlen
    return out


def _plot_length_combo(base: RunMetric, sft: RunMetric, dpo_best: RunMetric, out_dir: str) -> None:
    # Scheme C: fixed reference buckets across models.
    # Use best-DPO per-sample output length as the shared bucket definition.
    results_dir = os.path.dirname(base.path)
    base_res_p = os.path.join(results_dir, "eval_base_results.json")
    sft_res_p = os.path.join(results_dir, "eval_sft_results.json")
    dpo_res_p = os.path.join(results_dir, f"eval_dpo_results_{dpo_best.name}.json")
    if not (os.path.exists(base_res_p) and os.path.exists(sft_res_p) and os.path.exists(dpo_res_p)):
        return

    base_ok = _load_results_correct_by_index(base_res_p)
    sft_ok = _load_results_correct_by_index(sft_res_p)
    dpo_ok = _load_results_correct_by_index(dpo_res_p)
    ref_len = _load_results_output_len_by_index(dpo_res_p)
    if not ref_len:
        return

    common_idx = sorted(set(ref_len.keys()) & set(base_ok.keys()) & set(sft_ok.keys()) & set(dpo_ok.keys()))
    if not common_idx:
        return

    # Fixed 50-token buckets.
    bin_size = 50
    min_len = min(ref_len[i] for i in common_idx)
    max_len = max(ref_len[i] for i in common_idx)
    start = (min_len // bin_size) * bin_size
    end = ((max_len // bin_size) + 1) * bin_size

    bucket_ids: List[Tuple[int, int]] = []
    cur = start
    while cur < end:
        bucket_ids.append((cur, cur + bin_size - 1))
        cur += bin_size

    bucket_to_idx: Dict[str, List[int]] = {}
    for a, b in bucket_ids:
        label = f"{a}-{b}"
        bucket_to_idx[label] = []
    for i in common_idx:
        l = ref_len[i]
        a = (l // bin_size) * bin_size
        b = a + bin_size - 1
        label = f"{a}-{b}"
        if label in bucket_to_idx:
            bucket_to_idx[label].append(i)

    labels = [f"{a}-{b}" for a, b in bucket_ids]
    # Drop empty buckets.
    labels = [k for k in labels if len(bucket_to_idx.get(k, [])) > 0]
    # Remove ultra-long tail buckets (>849) for clearer, more reliable comparison.
    labels = [
        k
        for k in labels
        if (lambda m: int(m.group(2)) <= 849 if m else False)(re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", k))
    ]
    if not labels:
        return

    x = np.arange(len(labels))
    counts = np.array([len(bucket_to_idx[k]) for k in labels], dtype=float)

    def _acc_for(ok_map: Dict[int, bool], idxs: List[int]) -> float:
        if not idxs:
            return float("nan")
        return 100.0 * (sum(1 for ii in idxs if ok_map.get(ii, False)) / len(idxs))

    base_v = np.array([_acc_for(base_ok, bucket_to_idx[k]) for k in labels], dtype=float)
    sft_v = np.array([_acc_for(sft_ok, bucket_to_idx[k]) for k in labels], dtype=float)
    dpo_v = np.array([_acc_for(dpo_ok, bucket_to_idx[k]) for k in labels], dtype=float)

    fig, ax1 = plt.subplots(figsize=(10.2, 4.8))
    ax2 = ax1.twinx()
    ax2.set_zorder(0)
    ax1.set_zorder(1)
    ax1.patch.set_alpha(0.0)
    ax2.bar(x, counts, color="#d9d9e3", alpha=0.55, width=0.78, label="Sample count")

    ax1.plot(x, base_v, marker="o", markersize=3.5, linewidth=1.4, color="#bc4749", label="Base")
    ax1.plot(x, sft_v, marker="s", markersize=3.5, linewidth=1.4, color="#219ebc", label="SFT")
    dpo_leg = f"DPO (best): {_dpo_metrics_stem_display(dpo_best.name, compact=True)}"
    ax1.plot(x, dpo_v, marker="D", markersize=3.8, linewidth=1.6, color="#2b9348", label=dpo_leg)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.set_xlabel("Output Length Bucket (tokens)")
    ax1.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("Sample Count")
    ax1.set_title("Length-wise Accuracy with Sample Distribution (Fixed Reference Buckets)")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, ncol=4, loc="upper center")
    _save(fig, out_dir, "fig5_length_combo_barline_alt")


def _plot_hard_negative_stats_combo(results_dir: str, out_dir: str) -> None:
    repo_root = os.path.abspath(os.path.join(results_dir, "..", ".."))
    specs = [
        (
            "short_cot",
            os.path.join(repo_root, "Short_CoT_Generate", "train_short_cot_gt.json"),
            os.path.join(results_dir, "eval_dpo_ablation_metrics_short_only.json"),
        ),
        (
            "wrong_long_cot",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_rejected.json"),
            os.path.join(results_dir, "eval_dpo_ablation_metrics_wrong_only.json"),
        ),
        (
            "wrong_reason",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_wrong_reasoning_correct_decision.json"),
            os.path.join(results_dir, "eval_dpo_metrics_only_wrong_reason.json"),
        ),
        (
            "wrong_decision",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_correct_reasoning_wrong_decision.json"),
            os.path.join(results_dir, "eval_dpo_metrics_only_wrong_decision.json"),
        ),
        (
            "wrcd_crwd_mix",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_merged_hard_negatives_wrcd_over_crwd.json"),
            os.path.join(results_dir, "eval_dpo_metrics_wrcd_crwd.json"),
        ),
        (
            "none_reason",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt.json"),
            os.path.join(results_dir, "eval_dpo_metrics_none_reason.json"),
        ),
    ]

    labels: List[str] = []
    counts: List[float] = []
    accs: List[float] = []
    for label, data_p, metric_p in specs:
        if not os.path.exists(metric_p):
            continue
        m = _load_json(metric_p)
        acc = _pick_accuracy(m)
        if acc is None:
            continue
        labels.append(_hard_negative_category_display(label))
        counts.append(float(_count_json_items(data_p)))
        accs.append(acc * 100.0)

    if not labels:
        return

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9.2, 4.8))
    ax2 = ax1.twinx()
    ax2.set_zorder(0)
    ax1.set_zorder(1)
    ax1.patch.set_alpha(0.0)

    bars = ax2.bar(x, counts, color="#cfd8dc", alpha=0.65, width=0.64, label="Negative sample count")
    ax1.plot(x, accs, color="#1d3557", marker="o", linewidth=1.8, markersize=5, label="Accuracy")

    # highlight best accuracy point
    best_i = int(np.argmax(accs))
    ax1.scatter([x[best_i]], [accs[best_i]], color="#2b9348", s=55, zorder=4)

    ax1.set_xticks(x, labels, rotation=15, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("Sample Count")
    ax1.set_xlabel("Hard Negative Type")
    ax1.set_title("Hard-Negative Statistics: Count vs Accuracy")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    for xi, a in zip(x, accs):
        ax1.text(xi, a + 0.2, f"{a:.2f}", ha="center", va="bottom", fontsize=9, color="#1d3557")
    for rect, c in zip(bars, counts):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), f"{int(c)}", ha="center", va="bottom", fontsize=8, color="#455a64")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#c5c7ce",
        framealpha=0.95,
    )
    _save(fig, out_dir, "fig6_hard_negative_stats_combo_alt")


def _plot_hard_negative_stats_combo_normalized(results_dir: str, out_dir: str) -> None:
    repo_root = os.path.abspath(os.path.join(results_dir, "..", ".."))
    specs = [
        (
            "short_cot",
            os.path.join(repo_root, "Short_CoT_Generate", "train_short_cot_gt.json"),
            os.path.join(results_dir, "eval_dpo_ablation_metrics_short_only.json"),
        ),
        (
            "wrong_long_cot",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_rejected.json"),
            os.path.join(results_dir, "eval_dpo_ablation_metrics_wrong_only.json"),
        ),
        (
            "wrong_reason",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_wrong_reasoning_correct_decision.json"),
            os.path.join(results_dir, "eval_dpo_metrics_only_wrong_reason.json"),
        ),
        (
            "wrong_decision",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_correct_reasoning_wrong_decision.json"),
            os.path.join(results_dir, "eval_dpo_metrics_only_wrong_decision.json"),
        ),
        (
            "wrcd_crwd_mix",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_merged_hard_negatives_wrcd_over_crwd.json"),
            os.path.join(results_dir, "eval_dpo_metrics_wrcd_crwd.json"),
        ),
        (
            "none_reason",
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt.json"),
            os.path.join(results_dir, "eval_dpo_metrics_none_reason.json"),
        ),
    ]

    labels: List[str] = []
    counts: List[float] = []
    accs: List[float] = []
    for label, data_p, metric_p in specs:
        if not os.path.exists(metric_p):
            continue
        m = _load_json(metric_p)
        acc = _pick_accuracy(m)
        if acc is None:
            continue
        labels.append(_hard_negative_category_display(label))
        counts.append(float(_count_json_items(data_p)))
        accs.append(acc * 100.0)
    if not labels:
        return

    max_count = max(counts) if counts else 1.0
    rel_counts = [(c / max_count) if max_count > 0 else 0.0 for c in counts]

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9.2, 4.8))
    ax2 = ax1.twinx()
    ax2.set_zorder(0)
    ax1.set_zorder(1)
    ax1.patch.set_alpha(0.0)

    bars = ax2.bar(x, rel_counts, color="#d6ccc2", alpha=0.72, width=0.64, label="Relative sample count")
    ax1.plot(x, accs, color="#264653", marker="o", linewidth=1.8, markersize=5, label="Accuracy")

    best_i = int(np.argmax(accs))
    ax1.scatter([x[best_i]], [accs[best_i]], color="#2b9348", s=55, zorder=4)

    ax1.set_xticks(x, labels, rotation=15, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("Relative Count (max=1.0)")
    ax1.set_xlabel("Hard Negative Type")
    ax1.set_title("Hard-Negative Statistics: Relative Count vs Accuracy")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax2.set_ylim(0, 1.08)

    for xi, a in zip(x, accs):
        ax1.text(xi, a + 0.2, f"{a:.2f}", ha="center", va="bottom", fontsize=9, color="#264653")
    for rect, rc, c in zip(bars, rel_counts, counts):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height(),
            f"{rc:.2f}\n({int(c)})",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#5f4b32",
        )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#c5c7ce",
        framealpha=0.95,
    )
    _save(fig, out_dir, "fig6b_hard_negative_stats_combo_norm_alt")


def _plot_hit_ratio_grouped(
    base: RunMetric, sft: RunMetric, best_dpo: RunMetric, out_dir: str
) -> None:
    """
    Two hit notions from eval metrics JSON:
    - In-pool hit (HR_pool): candidate_match_rate — final text maps to some candidate
    - Top-1@candidate: accuracy_candidates — predicted candidate matches ground truth
    """
    stages = [
        ("Base", base.payload),
        ("SFT", sft.payload),
        (f"DPO (best)\n{_dpo_metrics_stem_display(best_dpo.name)}", best_dpo.payload),
    ]
    in_pool = []
    top1 = []
    for _name, p in stages:
        hr, t1 = _pick_hit_pair(p)
        in_pool.append(hr * 100.0)
        top1.append(t1 * 100.0)

    n = len(stages)
    x = np.arange(n)
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bars1 = ax.bar(x - width / 2, in_pool, width, label="In-pool hit (HR$_{pool}$)", color="#5c677d", edgecolor="#2f2f2f", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, top1, width, label="Top-1@candidate (Acc$_{cand}$)", color="#43aa8b", edgecolor="#2f2f2f", linewidth=0.5)
    ax.set_xticks(x, [s[0] for s in stages], rotation=0, ha="center")
    ax.set_ylabel("Hit ratio (%)")
    ax.set_title("Hit Ratio: In-Pool vs Candidate Top-1 (Base / SFT / DPO)")
    ax.set_ylim(0, max(100.0, max(in_pool + top1) * 1.12))
    ax.grid(axis="y", linestyle=":")
    ax.set_axisbelow(True)
    ax.legend(
        frameon=True,
        loc="lower left",
        fontsize=9,
        facecolor="white",
        edgecolor="#c5c7ce",
        framealpha=0.95,
    )
    for bars in (bars1, bars2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1d3557",
            )
    _save(fig, out_dir, "fig7_hit_ratio_grouped_alt")


def _plot_dpo_negative_accuracy_token_distribution(results_dir: str, out_dir: str) -> None:
    """
    Compare DPO test accuracy and token-length distribution statistics
    across negative-sample settings.
    """
    settings = [
        ("WR+CD only", "eval_dpo_metrics_only_wrong_reason.json"),
        ("CR+WD only", "eval_dpo_metrics_only_wrong_decision.json"),
        ("CR+WD + short", "eval_dpo_metrics_wrong_decision_short_cot.json"),
        ("WR+CD + short", "eval_dpo_metrics_wrcd.json"),
        ("WR+CD-priority mix", "eval_dpo_metrics_wrcd_crwd.json"),
        ("WR+CD + short (var.)", "eval_dpo_metrics_2wrcd.json"),
        ("No-reasoning", "eval_dpo_metrics_none_reason.json"),
        ("Short-CoT only", "eval_dpo_ablation_metrics_short_only.json"),
        ("Wrong-long-CoT only", "eval_dpo_ablation_metrics_wrong_only.json"),
    ]

    rows: List[Tuple[str, float, Dict[str, float]]] = []
    for label, fn in settings:
        p = os.path.join(results_dir, fn)
        if not os.path.exists(p):
            continue
        d = _load_json(p)
        acc = d.get("accuracy_candidates", None)
        hist = d.get("output_tokens_hist", None)
        if not isinstance(acc, (int, float)) or not isinstance(hist, dict):
            continue
        clean_hist: Dict[str, float] = {}
        for k, v in hist.items():
            if isinstance(k, str) and isinstance(v, (int, float)):
                clean_hist[k] = float(v)
        if not clean_hist:
            continue
        rows.append((label, float(acc) * 100.0, clean_hist))

    if not rows:
        return

    rows.sort(key=lambda x: x[1], reverse=True)
    labels = [r[0] for r in rows]
    accs = np.array([r[1] for r in rows], dtype=float)

    # Build a unified, ordered bucket axis for token distributions.
    all_buckets = set()
    for _, _, h in rows:
        all_buckets.update(h.keys())

    def _bucket_start(bucket: str) -> float:
        m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(bucket))
        if not m:
            return 1e12
        return float(m.group(1))

    bucket_labels = sorted(all_buckets, key=_bucket_start)
    if not bucket_labels:
        return

    # row-wise normalized bucket ratios (%), shape: [settings, buckets]
    mat = np.zeros((len(rows), len(bucket_labels)), dtype=float)
    for i, (_, _, h) in enumerate(rows):
        total = float(sum(h.values()))
        if total <= 0:
            continue
        for j, b in enumerate(bucket_labels):
            mat[i, j] = 100.0 * float(h.get(b, 0.0)) / total

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.0, 8.2), gridspec_kw={"height_ratios": [1.0, 1.35]}
    )

    bar_colors = ["#7b88a8"] * len(labels)
    best_i = int(np.argmax(accs))
    bar_colors[best_i] = "#2b9348"
    bars = ax1.bar(
        x,
        accs,
        width=0.68,
        color=bar_colors,
        edgecolor="#2f2f2f",
        linewidth=0.5,
        label="Accuracy (Acc$_{cand}$)",
    )

    hm = ax2.imshow(mat, aspect="auto", cmap="YlGnBu", interpolation="nearest")

    ax2.set_yticks(np.arange(len(rows)))
    ax2.set_yticklabels(labels)
    ax2.set_xticks(np.arange(len(bucket_labels)))
    ax2.set_xticklabels(bucket_labels, rotation=35, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax2.set_ylabel("Negative setting")
    ax2.set_xlabel("Output-token bucket")
    ax1.set_title("DPO Negative Settings: Test Accuracy and Token Bucket Distribution")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_xlabel("DPO negative-sample setting")

    for rect, a in zip(bars, accs):
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.18,
            f"{a:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111827",
        )

    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#c5c7ce",
        framealpha=0.95,
    )
    cbar = fig.colorbar(hm, ax=ax2, fraction=0.03, pad=0.015)
    cbar.set_label("Bucket proportion within setting (%)")

    _save(fig, out_dir, "fig8_dpo_negative_accuracy_token_distribution_alt")

    # Smoothed visualization-only variant (appendix-friendly).
    fig_s, (ax1s, ax2s) = plt.subplots(
        2, 1, figsize=(12.0, 8.2), gridspec_kw={"height_ratios": [1.0, 1.35]}
    )
    bars_s = ax1s.bar(
        x,
        accs,
        width=0.68,
        color=bar_colors,
        edgecolor="#2f2f2f",
        linewidth=0.5,
        label="Accuracy (Acc$_{cand}$)",
    )
    # Smooth only within each DPO setting (row-wise along buckets), never across settings (rows).
    # We implement this by 1D upsampling per row, then render with nearest interpolation to keep
    # row boundaries crisp.
    upsample = 6  # larger -> smoother within-row appearance
    x_old = np.arange(mat.shape[1], dtype=float)
    x_new = np.linspace(0.0, float(mat.shape[1] - 1), int(mat.shape[1] * upsample), dtype=float)
    mat_row_smooth = np.zeros((mat.shape[0], x_new.shape[0]), dtype=float)
    for i in range(mat.shape[0]):
        mat_row_smooth[i, :] = np.interp(x_new, x_old, mat[i, :])

    hm_s = ax2s.imshow(mat_row_smooth, aspect="auto", cmap="YlGnBu", interpolation="nearest")

    ax2s.set_yticks(np.arange(len(rows)))
    ax2s.set_yticklabels(labels)
    # Place bucket tick labels at the corresponding upsampled positions.
    tick_pos = np.arange(len(bucket_labels), dtype=float) * float(upsample)
    ax2s.set_xticks(tick_pos)
    ax2s.set_xticklabels(bucket_labels, rotation=35, ha="right")
    ax1s.set_ylabel("Accuracy (%)")
    ax2s.set_ylabel("Negative setting")
    ax2s.set_xlabel("Output-token bucket")
    ax1s.set_title("DPO Negative Settings: Accuracy + Smoothed Token-Bucket View")
    ax1s.grid(axis="y")
    ax1s.set_axisbelow(True)
    ax1s.set_xticks(x)
    ax1s.set_xticklabels(labels, rotation=20, ha="right")
    ax1s.set_xlabel("DPO negative-sample setting")

    for rect, a in zip(bars_s, accs):
        ax1s.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.18,
            f"{a:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111827",
        )
    ax1s.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#c5c7ce",
        framealpha=0.95,
    )
    cbar_s = fig_s.colorbar(hm_s, ax=ax2s, fraction=0.03, pad=0.015)
    cbar_s.set_label("Bucket proportion within setting (%)")
    ax2s.text(
        0.0,
        -0.22,
        "Note: heatmap is smoothed within each setting (row-wise) for readability only; quantitative conclusions use the discrete map.",
        transform=ax2s.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#4b5563",
    )
    _save(fig_s, out_dir, "fig8b_dpo_negative_accuracy_token_distribution_smoothed_alt")


def _plot_debug_full_token_bucket_heatmap(results_dir: str, out_dir: str) -> None:
    """
    Debug/self-check plot: include *all* available test metrics and show token-bucket
    distribution heatmap (row-wise normalized). Not intended for the paper.
    """
    metric_files: List[Tuple[str, str]] = []
    base_p = os.path.join(results_dir, "eval_base_metrics.json")
    sft_p = os.path.join(results_dir, "eval_sft_metrics.json")
    if os.path.exists(base_p):
        metric_files.append(("Base", base_p))
    if os.path.exists(sft_p):
        metric_files.append(("SFT", sft_p))

    # All DPO metrics (including hparam grid and named stems).
    for fn in sorted(os.listdir(results_dir)):
        if fn.startswith("eval_dpo_metrics_") and fn.endswith(".json"):
            stem = fn.replace("eval_dpo_metrics_", "").replace(".json", "")
            metric_files.append((f"DPO: {_dpo_metrics_stem_display(stem, compact=True)}", os.path.join(results_dir, fn)))
        if fn.startswith("eval_dpo_ablation_metrics_") and fn.endswith(".json"):
            metric_files.append((fn.replace("eval_", "").replace("_metrics.json", "").replace("_", " "), os.path.join(results_dir, fn)))

    rows: List[Tuple[str, float, Dict[str, float]]] = []
    all_buckets = set()
    for label, p in metric_files:
        try:
            d = _load_json(p)
        except Exception:
            continue
        acc = _pick_accuracy(d)
        hist = d.get("output_tokens_hist", None)
        if acc is None or not isinstance(hist, dict):
            continue
        clean_hist: Dict[str, float] = {}
        for k, v in hist.items():
            if isinstance(k, str) and isinstance(v, (int, float)):
                clean_hist[k] = float(v)
        if not clean_hist:
            continue
        rows.append((label, float(acc) * 100.0, clean_hist))
        all_buckets.update(clean_hist.keys())

    if not rows or not all_buckets:
        return

    def _bucket_start(bucket: str) -> float:
        m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(bucket))
        if not m:
            return 1e12
        return float(m.group(1))

    bucket_labels = sorted(all_buckets, key=_bucket_start)
    mat = np.zeros((len(rows), len(bucket_labels)), dtype=float)
    accs = np.zeros((len(rows),), dtype=float)
    for i, (_label, a, h) in enumerate(rows):
        accs[i] = float(a)
        total = float(sum(h.values()))
        if total <= 0:
            continue
        for j, b in enumerate(bucket_labels):
            mat[i, j] = 100.0 * float(h.get(b, 0.0)) / total

    # Figure sizing: scale height with number of rows.
    fig_h = max(6.5, 0.34 * len(rows))
    fig, (ax_bar, ax) = plt.subplots(
        1,
        2,
        figsize=(14.6, fig_h),
        gridspec_kw={"width_ratios": [1.15, 3.2], "wspace": 0.05},
        sharey=True,
    )

    y = np.arange(len(rows))
    # Accuracy barh (left)
    bar_colors = ["#adb5bd"] * len(rows)
    if len(accs) > 0:
        bar_colors[int(np.nanargmax(accs))] = "#2b9348"
    ax_bar.barh(y, accs, color=bar_colors, edgecolor="#2f2f2f", linewidth=0.4)
    ax_bar.set_xlabel("Acc$_{cand}$ (%)")
    ax_bar.grid(axis="x", linestyle=":", alpha=0.7)
    ax_bar.set_axisbelow(True)
    ax_bar.invert_yaxis()
    for yi, a in zip(y, accs):
        ax_bar.text(a + 0.15, yi, f"{a:.2f}", va="center", ha="left", fontsize=8, color="#111827")

    # Heatmap (right)
    hm = ax.imshow(mat, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xticks(np.arange(len(bucket_labels)))
    ax.set_xticklabels(bucket_labels, rotation=35, ha="right", fontsize=9)
    ax.set_xlabel("Output-token bucket")
    ax.set_title("DEBUG (NOT FOR PAPER): Full Test Token-Bucket Heatmap (+ Accuracy)")
    cbar = fig.colorbar(hm, ax=ax, fraction=0.03, pad=0.015)
    cbar.set_label("Bucket proportion within run (%)")
    _save(fig, out_dir, "DEBUG_NOT_FOR_PAPER_full_test_token_bucket_heatmap_plus_accuracy")

    # Row-wise smoothed variant: smooth within each run along buckets, never across runs.
    upsample = 6
    x_old = np.arange(mat.shape[1], dtype=float)
    x_new = np.linspace(0.0, float(mat.shape[1] - 1), int(mat.shape[1] * upsample), dtype=float)
    mat_row_smooth = np.zeros((mat.shape[0], x_new.shape[0]), dtype=float)
    for i in range(mat.shape[0]):
        mat_row_smooth[i, :] = np.interp(x_new, x_old, mat[i, :])

    fig2, (ax_bar2, axr) = plt.subplots(
        1,
        2,
        figsize=(14.6, fig_h),
        gridspec_kw={"width_ratios": [1.15, 3.2], "wspace": 0.05},
        sharey=True,
    )
    ax_bar2.barh(y, accs, color=bar_colors, edgecolor="#2f2f2f", linewidth=0.4)
    ax_bar2.set_xlabel("Acc$_{cand}$ (%)")
    ax_bar2.grid(axis="x", linestyle=":", alpha=0.7)
    ax_bar2.set_axisbelow(True)
    ax_bar2.invert_yaxis()
    for yi, a in zip(y, accs):
        ax_bar2.text(a + 0.15, yi, f"{a:.2f}", va="center", ha="left", fontsize=8, color="#111827")

    hm2 = axr.imshow(mat_row_smooth, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    axr.set_yticks(y)
    axr.set_yticklabels([r[0] for r in rows], fontsize=9)
    tick_pos = np.arange(len(bucket_labels), dtype=float) * float(upsample)
    axr.set_xticks(tick_pos)
    axr.set_xticklabels(bucket_labels, rotation=35, ha="right", fontsize=9)
    axr.set_xlabel("Output-token bucket")
    axr.set_title("DEBUG (NOT FOR PAPER): Full Test Token-Bucket Heatmap (+ Accuracy, Row-wise Smoothed)")
    cbar2 = fig2.colorbar(hm2, ax=axr, fraction=0.03, pad=0.015)
    cbar2.set_label("Bucket proportion within run (%)")
    _save(fig2, out_dir, "DEBUG_NOT_FOR_PAPER_full_test_token_bucket_heatmap_plus_accuracy_row_smoothed")


def _plot_bucket_accuracy_support_selected(results_dir: str, out_dir: str) -> None:
    """
    Paper-friendly interpretability plot:
    bucket-wise simple accuracy heatmap for selected settings, with transparency driven by support (bucket count).
    - Color = bucket accuracy (%)
    - Alpha = min(1, count / support_scale)
    """
    selected = [
        ("WR+CD only", "eval_dpo_metrics_only_wrong_reason.json"),
        ("CR+WD only", "eval_dpo_metrics_only_wrong_decision.json"),
        ("WR+CD-priority mix", "eval_dpo_metrics_wrcd_crwd.json"),
        ("CR+WD + short", "eval_dpo_metrics_wrong_decision_short_cot.json"),
        ("WR+CD + short", "eval_dpo_metrics_wrcd.json"),
        ("No-reasoning", "eval_dpo_metrics_none_reason.json"),
    ]

    rows: List[Tuple[str, Dict[str, float], Dict[str, float]]] = []
    all_buckets = set()
    for label, fn in selected:
        p = os.path.join(results_dir, fn)
        if not os.path.exists(p):
            continue
        d = _load_json(p)
        acc_map = d.get("output_tokens_bucket_simple_accuracy", None)
        cnt_map = d.get("output_tokens_bucket_simple_count", None)
        if not isinstance(acc_map, dict) or not isinstance(cnt_map, dict):
            continue
        acc_clean: Dict[str, float] = {}
        cnt_clean: Dict[str, float] = {}
        for k, v in acc_map.items():
            if isinstance(k, str) and isinstance(v, (int, float)):
                acc_clean[k] = float(v) * 100.0
        for k, v in cnt_map.items():
            if isinstance(k, str) and isinstance(v, (int, float)):
                cnt_clean[k] = float(v)
        if not acc_clean or not cnt_clean:
            continue
        rows.append((label, acc_clean, cnt_clean))
        all_buckets.update(acc_clean.keys())
        all_buckets.update(cnt_clean.keys())

    if not rows or not all_buckets:
        return

    def _bucket_start(bucket: str) -> float:
        m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(bucket))
        if not m:
            return 1e12
        return float(m.group(1))

    bucket_labels = sorted(all_buckets, key=_bucket_start)
    n_r, n_c = len(rows), len(bucket_labels)
    acc_mat = np.full((n_r, n_c), np.nan, dtype=float)
    cnt_mat = np.zeros((n_r, n_c), dtype=float)
    for i, (_label, a_map, c_map) in enumerate(rows):
        for j, b in enumerate(bucket_labels):
            if b in a_map:
                acc_mat[i, j] = float(a_map[b])
            if b in c_map:
                cnt_mat[i, j] = float(c_map[b])

    support_scale = 120.0  # ~ "fully opaque" at 120 samples per bucket
    alpha_mat = np.clip(cnt_mat / support_scale, 0.10, 1.0)  # keep faint grid visible

    fig, ax = plt.subplots(figsize=(12.8, 4.8))
    # Render: use imshow for colors, then apply per-cell alpha via RGBA.
    cmap = plt.get_cmap("YlGnBu")
    vmin = np.nanmin(acc_mat)
    vmax = np.nanmax(acc_mat)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(np.nan_to_num(acc_mat, nan=vmin)))
    rgba[..., 3] = alpha_mat
    im = ax.imshow(rgba, aspect="auto", interpolation="nearest")

    ax.set_yticks(np.arange(n_r))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels(bucket_labels, rotation=35, ha="right")
    ax.set_xlabel("Output-token bucket")
    ax.set_ylabel("Negative setting")
    ax.set_title("Bucket-wise Accuracy (color) with Support (opacity)")

    # Colorbar based on the underlying scalar norm (accuracy).
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.015)
    cbar.set_label("Bucket simple accuracy (%)")

    # Small legend note.
    ax.text(
        0.0,
        -0.22,
        f"Opacity indicates bucket sample support (opaque at ~{int(support_scale)} samples; faint cells are low-support).",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#4b5563",
    )
    _save(fig, out_dir, "fig9_bucket_accuracy_support_selected_alt")


def _plot_positive_filtering_effect(sft: RunMetric, results_dir: str, out_dir: str) -> None:
    """
    Show whether filtering positive samples by reasoning-decision consistency
    improves the strongest WR+CD negative setting.
    """
    repo_root = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
    specs = [
        (
            "Full positives\n+ WR+CD",
            os.path.join(results_dir, "eval_dpo_metrics_only_wrong_reason.json"),
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt.json"),
        ),
        (
            "Top-consistency positives\n+ WR+CD",
            os.path.join(results_dir, "eval_dpo_metrics_top_positive_wrcd_negative.json"),
            os.path.join(repo_root, "Long_CoT_Generate", "train_long_cot_gt_top_reason_decision_similarity.json"),
        ),
    ]
    rows = []
    for label, metric_path, data_path in specs:
        if not os.path.exists(metric_path):
            continue
        payload = _load_json(metric_path)
        acc = _pick_accuracy(payload)
        if acc is None:
            continue
        rows.append(
            {
                "label": label,
                "acc": acc * 100.0,
                "tokens": float(payload.get("avg_output_tokens", 0.0)),
                "count": _count_json_items(data_path),
            }
        )
    if len(rows) < 2:
        return

    labels = [r["label"] for r in rows]
    accs = [r["acc"] for r in rows]
    tokens = [r["tokens"] for r in rows]
    counts = [r["count"] for r in rows]
    x = np.arange(len(rows))

    fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
    bars = ax1.bar(
        x,
        accs,
        width=0.48,
        color=["#84a98c", "#3a7d44"],
        edgecolor="#2f2f2f",
        linewidth=0.6,
        label="Accuracy",
    )
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Candidate accuracy (%)")
    ax1.set_ylim(max(0, min(accs) - 2.2), max(accs) + 1.5)
    ax1.set_title("Positive-Sample Filtering Effect")
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)
    for i, rect in enumerate(bars):
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.12,
            f"{accs[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1f2937",
        )

    ax2 = ax1.twinx()
    ax2.plot(x, counts, marker="o", linewidth=1.6, color="#577590", label="Positive samples")
    ax2.set_ylabel("Positive samples")
    ax2.set_ylim(0, max(counts) * 1.25)
    for xi, c in zip(x, counts):
        ax2.text(xi, c + max(counts) * 0.035, f"{c}", ha="center", va="bottom", fontsize=9, color="#334155")

    rel_vs_sft = (accs[-1] - sft.acc * 100.0) / (sft.acc * 100.0) * 100.0 if sft.acc else 0.0
    rel_vs_full = (accs[-1] - accs[0]) / accs[0] * 100.0 if accs[0] else 0.0
    ax1.text(
        0.5,
        0.04,
        f"Top-consistency setting: {rel_vs_sft:+.2f}% vs SFT, {rel_vs_full:+.2f}% vs full positives",
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#1f2937",
        bbox=dict(facecolor="white", edgecolor="#c5c7ce", boxstyle="round,pad=0.32", alpha=0.95),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#c5c7ce")
    _save(fig, out_dir, "fig10_positive_filtering_effect_alt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    ap.add_argument("--plots-dir", type=str, default=PLOTS_DIR)
    args = ap.parse_args()

    _set_alt_style()
    base, sft, dpo_runs = _collect_key_metrics(args.results_dir)
    if not dpo_runs:
        raise RuntimeError("No DPO metrics files found in results directory.")
    best_dpo = max(dpo_runs, key=lambda x: x.acc)

    print(f"[info] base={base.acc*100:.2f} sft={sft.acc*100:.2f} best_dpo={best_dpo.name}:{best_dpo.acc*100:.2f}")
    _plot_stage_progress(base, sft, dpo_runs, args.plots_dir)
    _plot_hparam_heatmap(dpo_runs, args.plots_dir)
    _plot_hparam_main_effects(dpo_runs, args.plots_dir)
    _plot_pareto(base, sft, dpo_runs, args.plots_dir)
    _plot_ablation(args.results_dir, args.plots_dir)
    _plot_length_combo(base, sft, best_dpo, args.plots_dir)
    _plot_hard_negative_stats_combo(args.results_dir, args.plots_dir)
    _plot_hard_negative_stats_combo_normalized(args.results_dir, args.plots_dir)
    _plot_hit_ratio_grouped(base, sft, best_dpo, args.plots_dir)
    _plot_dpo_negative_accuracy_token_distribution(args.results_dir, args.plots_dir)
    _plot_debug_full_token_bucket_heatmap(args.results_dir, args.plots_dir)
    _plot_bucket_accuracy_support_selected(args.results_dir, args.plots_dir)
    _plot_positive_filtering_effect(sft, args.results_dir, args.plots_dir)
    print(f"[done] saved figures to: {args.plots_dir}")


if __name__ == "__main__":
    main()
