from __future__ import annotations

import math
from typing import Dict, List, Any, Optional


def _pearson_r(xs: List[float], ys: List[float]) -> Optional[float]:
    """Pearson 相关系数；方差为 0 时返回 None。"""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx < 1e-12 or vy < 1e-12:
        return None
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return cov / math.sqrt(vx * vy)


def histogram_bins(lengths: List[int], bin_size: int = 50) -> Dict[str, int]:
    """
    将 token lengths 统计成直方图：
    - bin_size=50 表示区间为 [0-49], [50-99], ...
    """
    if not lengths:
        return {}
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")

    hist: Dict[str, int] = {}
    for L in lengths:
        if L is None:
            continue
        try:
            Li = int(L)
        except Exception:
            continue
        start = (Li // bin_size) * bin_size
        end = start + bin_size - 1
        key = f"{start}-{end}"
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0].split("-")[0])))


def avg(xs: List[int]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / len(xs)


def compute_output_length_stats_from_lengths(
    lengths: List[int],
    bin_size: int = 50,
) -> Dict[str, Any]:
    if not lengths:
        return {
            "avg_output_tokens": 0.0,
            "output_tokens_min": 0,
            "output_tokens_max": 0,
            "output_tokens_hist": {},
            "output_tokens_hist_bin_size": bin_size,
        }

    lengths_int = [int(x) for x in lengths if x is not None]
    if not lengths_int:
        return {
            "avg_output_tokens": 0.0,
            "output_tokens_min": 0,
            "output_tokens_max": 0,
            "output_tokens_hist": {},
            "output_tokens_hist_bin_size": bin_size,
        }

    return {
        "avg_output_tokens": avg(lengths_int),
        "output_tokens_min": min(lengths_int),
        "output_tokens_max": max(lengths_int),
        "output_tokens_hist": histogram_bins(lengths_int, bin_size=bin_size),
        "output_tokens_hist_bin_size": bin_size,
    }


def compute_output_length_bucket_accuracy(
    records: List[Dict[str, Any]],
    *,
    len_field: str = "output_tokens_len",
    correct_field: str = "is_simple_correct",
    bin_size: int = 50,
) -> Dict[str, Any]:
    """
    按 token length 的分布块（bin）计算正确率：
    - accuracy 口径：records 中 correct_field 为 True 的比例
    - 返回：
      - output_tokens_bucket_simple_accuracy: { "300-349": 0.72, ... }
      - output_tokens_bucket_simple_count: { "300-349": 18, ... }
    """
    if not records:
        return {
            "output_tokens_bucket_simple_accuracy": {},
            "output_tokens_bucket_simple_count": {},
            "output_tokens_bucket_accuracy_bin_size": bin_size,
        }

    # bin -> [correct_count, total_count]
    bucket_counts: Dict[str, int] = {}
    bucket_correct: Dict[str, int] = {}

    for r in records:
        if not isinstance(r, dict):
            continue
        L = r.get(len_field)
        if L is None or (isinstance(L, str) and not L.strip()):
            continue
        try:
            Li = int(L)
        except Exception:
            continue

        start = (Li // bin_size) * bin_size
        end = start + bin_size - 1
        key = f"{start}-{end}"

        total = bucket_counts.get(key, 0) + 1
        bucket_counts[key] = total

        is_correct = bool(r.get(correct_field, False))
        if is_correct:
            bucket_correct[key] = bucket_correct.get(key, 0) + 1

    # accuracy per bin
    bucket_acc: Dict[str, float] = {}
    for k, total in bucket_counts.items():
        correct = bucket_correct.get(k, 0)
        bucket_acc[k] = correct / total if total > 0 else 0.0

    # sort by bin start
    def sort_key(bin_key: str) -> int:
        return int(bin_key.split("-")[0])

    bucket_acc_sorted = {k: bucket_acc[k] for k in sorted(bucket_acc.keys(), key=sort_key)}
    bucket_count_sorted = {k: bucket_counts[k] for k in sorted(bucket_counts.keys(), key=sort_key)}

    return {
        "output_tokens_bucket_simple_accuracy": bucket_acc_sorted,
        "output_tokens_bucket_simple_count": bucket_count_sorted,
        "output_tokens_bucket_accuracy_bin_size": bin_size,
    }


def compute_length_correctness_relation(
    records: List[Dict[str, Any]],
    *,
    len_field: str = "output_tokens_len",
    correct_field: str = "is_simple_correct",
    num_quartiles: int = 4,
) -> Dict[str, Any]:
    """
    输出长度与是否正确之间的关联统计，便于实验和答辩中做「长度–准确率」分析：

    - pearson_r_length_vs_correct：长度与 0/1 正确标签的 Pearson（即点二列相关的一种常用实现）
    - avg_output_tokens_when_correct / avg_output_tokens_when_incorrect：对/错样本的平均生成长度
    - output_tokens_quartile_*：按输出长度从小到大分成 num_quartiles 段（样本数近似相等），
      每段的简单正确率与样本量；quartile_token_range 给出该段长度的 min-max
    """
    empty: Dict[str, Any] = {
        "pearson_r_length_vs_correct": None,
        "avg_output_tokens_when_correct": 0.0,
        "avg_output_tokens_when_correct_n": 0,
        "avg_output_tokens_when_incorrect": 0.0,
        "avg_output_tokens_when_incorrect_n": 0,
        "output_tokens_quartile_simple_accuracy": {},
        "output_tokens_quartile_simple_count": {},
        "output_tokens_quartile_token_range": {},
        "output_tokens_length_correctness_num_quartiles": num_quartiles,
    }

    if not records or num_quartiles < 2:
        return empty

    pairs: List[tuple[int, float]] = []
    for r in records:
        if not isinstance(r, dict):
            continue
        raw = r.get(len_field)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        try:
            L = int(raw)
        except Exception:
            continue
        y = 1.0 if bool(r.get(correct_field, False)) else 0.0
        pairs.append((L, y))

    n = len(pairs)
    if n == 0:
        return empty

    xs = [float(p[0]) for p in pairs]
    ys = [p[1] for p in pairs]
    r_len_correct = _pearson_r(xs, ys)

    correct_lens = [p[0] for p in pairs if p[1] >= 0.5]
    wrong_lens = [p[0] for p in pairs if p[1] < 0.5]

    def _avg(vals: List[int]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    pairs.sort(key=lambda t: t[0])
    q_acc: Dict[str, float] = {}
    q_cnt: Dict[str, int] = {}
    q_range: Dict[str, str] = {}

    for q in range(num_quartiles):
        start = q * n // num_quartiles
        end = (q + 1) * n // num_quartiles if q < num_quartiles - 1 else n
        chunk = pairs[start:end]
        if not chunk:
            continue
        label = f"Q{q + 1}"
        cnt = len(chunk)
        acc = sum(c for _, c in chunk) / cnt
        L_min = chunk[0][0]
        L_max = chunk[-1][0]
        q_acc[label] = float(acc)
        q_cnt[label] = int(cnt)
        q_range[label] = f"{L_min}-{L_max}"

    return {
        "pearson_r_length_vs_correct": r_len_correct,
        "avg_output_tokens_when_correct": _avg(correct_lens),
        "avg_output_tokens_when_correct_n": len(correct_lens),
        "avg_output_tokens_when_incorrect": _avg(wrong_lens),
        "avg_output_tokens_when_incorrect_n": len(wrong_lens),
        "output_tokens_quartile_simple_accuracy": q_acc,
        "output_tokens_quartile_simple_count": q_cnt,
        "output_tokens_quartile_token_range": q_range,
        "output_tokens_length_correctness_num_quartiles": num_quartiles,
    }

