"""
为已有的 eval_*_results*.json 补充 output length 统计，并写回对应的 eval_*_metrics*.json。

用法示例：
python add_output_length_stats_to_metrics.py --dir ./results
python add_output_length_stats_to_metrics.py --dir Reasoning_Eval --tokenizer-path ../models/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from transformers import AutoTokenizer

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from output_length_stats import (
    compute_output_length_stats_from_lengths,
    compute_output_length_bucket_accuracy,
    compute_length_correctness_relation,
)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def infer_results_path(metrics_path: str) -> str:
    base = os.path.basename(metrics_path)
    # eval_xxx_metrics.json -> eval_xxx_results.json
    # eval_dpo_metrics_1e-6.json -> eval_dpo_results_1e-6.json
    results_base = base.replace("_metrics", "_results", 1)
    results_base = results_base.replace("metrics", "results", 1)
    return os.path.join(os.path.dirname(metrics_path), results_base)


def get_record_output_tokens(record: Dict[str, Any], tokenizer, prediction_field: str) -> Optional[int]:
    # 使用 records 内已有字段（如果 eval 脚本已写入）
    if "output_tokens_len" in record:
        try:
            return int(record["output_tokens_len"])
        except Exception:
            pass
    if "output_tokens" in record:
        try:
            return int(record["output_tokens"])
        except Exception:
            pass

    text = record.get(prediction_field, "")
    if not isinstance(text, str) or not text:
        return None

    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    input_ids = enc.get("input_ids", [])
    return len(input_ids)


def main():
    parser = argparse.ArgumentParser(description="给已存在的 metrics 写入 output length 统计（基于 results）")
    parser.add_argument("--dir", type=str, default="./results", help="结果/指标文件所在目录")
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=os.path.join("..", "models", "Qwen2.5-7B-Instruct"),
        help="用于 token 统计的 tokenizer 路径",
    )
    parser.add_argument("--bin-size", type=int, default=50, help="直方图 bin 大小（token）")
    parser.add_argument("--prediction-field", type=str, default="prediction_raw", help="results 中输出字段名")
    args = parser.parse_args()

    dir_path = os.path.abspath(args.dir)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 遍历 metrics 文件
    metric_files = [f for f in os.listdir(dir_path) if f.startswith("eval_") and "metrics" in f and f.endswith(".json")]
    if not metric_files:
        print(f"[add_output_length_stats_to_metrics] No metrics files found in: {dir_path}")
        return

    updated = 0
    for mf in sorted(metric_files):
        metrics_path = os.path.join(dir_path, mf)
        results_path = infer_results_path(metrics_path)
        if not os.path.exists(results_path):
            # 没找到对应 results 就跳过
            continue

        results = load_json(results_path)
        if not isinstance(results, list):
            print(f"[skip] results not list: {results_path}")
            continue

        lengths: List[int] = []
        for rec in results:
            if not isinstance(rec, dict):
                continue
            tok_len = get_record_output_tokens(rec, tokenizer, args.prediction_field)
            if tok_len is not None:
                lengths.append(tok_len)
                # 为 bucket 统计补齐字段（compute_output_length_bucket_accuracy 默认读 output_tokens_len）
                rec["output_tokens_len"] = int(tok_len)

        length_stats = compute_output_length_stats_from_lengths(lengths, bin_size=args.bin_size)
        bucket_stats = compute_output_length_bucket_accuracy(
            results,
            len_field="output_tokens_len",
            correct_field="is_simple_correct",
            bin_size=args.bin_size,
        )
        relation_stats = compute_length_correctness_relation(
            results,
            len_field="output_tokens_len",
            correct_field="is_simple_correct",
        )

        metrics = load_json(metrics_path)
        if not isinstance(metrics, dict):
            print(f"[skip] metrics not dict: {metrics_path}")
            continue

        metrics.update(length_stats)
        metrics.update(bucket_stats)
        metrics.update(relation_stats)
        save_json(metrics_path, metrics)
        updated += 1
        print(f"[updated] {os.path.basename(metrics_path)} (n={len(lengths)})")

    print(f"[done] updated {updated} metrics files.")


if __name__ == "__main__":
    main()

