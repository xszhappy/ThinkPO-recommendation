"""
Long CoT：Step2 计算正确率并导出 rejected

规则：
- 使用 Step1 生成的 train_long_cot.json
- 若 recommendation_decision 与 answer 匹配，则视为 correct
- 若不匹配，则导出该样本到 train_long_cot_gt_rejected.json
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict

# 便于作为独立脚本运行：把 repo 根目录加入 sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from Long_CoT_Generate.data_loader import DataLoader
from Long_CoT_Generate.matching_utils import check_decision_match


def main():
    parser = argparse.ArgumentParser(description="Long CoT Step2：评估正确率并导出 rejected")
    parser.add_argument("--input", "-i", type=str, default="train_long_cot.json", help="Step1 输出文件")
    parser.add_argument("--output", "-o", type=str, default="train_long_cot_gt_rejected.json", help="导出 rejected 文件")
    parser.add_argument("--start", type=int, default=0, help="起始索引（默认 0）")
    parser.add_argument("--end", type=int, default=None, help="结束索引（默认处理全部）")
    args = parser.parse_args()

    loader = DataLoader()
    input_data: Dict[str, Any] = loader.load_json(args.input)

    total = len(input_data)
    end_idx = args.end if args.end is not None else total

    correct = 0
    rejected: Dict[str, Any] = {}

    considered = 0
    unmatched_ids = []

    for idx in range(args.start, min(end_idx, total)):
        key = str(idx)
        if key not in input_data:
            continue
        considered += 1
        item = input_data[key]
        rec = item.get("recommendation_decision", "")
        answer = item.get("answer", "")

        if check_decision_match(rec, answer):
            correct += 1
        else:
            rejected[key] = item.copy()
            if len(unmatched_ids) < 50:
                unmatched_ids.append(key)

    accuracy = (correct / considered * 100.0) if considered else 0.0
    print("=" * 60)
    print("[Step2 完成] Long CoT")
    print(f"[统计] considered: {considered}")
    print(f"[统计] correct: {correct}")
    print(f"[统计] rejected: {len(rejected)}")
    print(f"[统计] accuracy: {accuracy:.2f}%")
    if unmatched_ids:
        print(f"[示例不匹配ID] {', '.join(unmatched_ids)}{'...' if len(unmatched_ids) >= 50 else ''}")

    loader.save_json(rejected, args.output)

    # 写一个简单 log，便于追踪运行参数
    log_path = args.output.replace(".json", "_split_log.txt")
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"input={args.input}\n")
            f.write(f"output={args.output}\n")
            f.write(f"start={args.start}, end={end_idx}\n")
            f.write(f"considered={considered}\n")
            f.write(f"correct={correct}\n")
            f.write(f"rejected={len(rejected)}\n")
            f.write(f"accuracy={accuracy:.4f}\n")
            f.write("\n")
            f.write("unmatched_ids_sample=\n")
            f.write(", ".join(unmatched_ids) + "\n")
    except Exception as e:
        print(f"[警告] 写入 split log 失败: {e}")


if __name__ == "__main__":
    main()

