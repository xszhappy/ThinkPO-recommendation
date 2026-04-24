"""
Short CoT：Step3 使用 answer 对 Step2 的 rejected 进行纠错并与原先 correct 合并
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from Short_CoT_Generate.data_loader import DataLoader
from Short_CoT_Generate.matching_utils import check_decision_match
from Short_CoT_Generate.correct_utils import CorrectPromptBuilder, correct_one_rejected_item
from Short_CoT_Generate.api_client import OllamaAPIClient
from Short_CoT_Generate.data_processor import DataProcessor


def _int_key(k: str) -> int:
    try:
        return int(k)
    except Exception:
        return 10**18


def main():
    parser = argparse.ArgumentParser(description="Short CoT Step3：纠错 rejected 并合并为 train_short_cot_gt.json")
    parser.add_argument("--input", "-i", type=str, default="train_short_cot.json", help="Step1 输出文件")
    parser.add_argument("--rejected", "-r", type=str, default="train_short_cot_gt_rejected.json", help="Step2 输出的 rejected 文件")
    parser.add_argument("--output", "-o", type=str, default="train_short_cot_gt.json", help="最终输出文件")
    parser.add_argument("--start", type=int, default=0, help="起始索引（按 key 的数值过滤）")
    parser.add_argument("--end", type=int, default=None, help="结束索引（默认处理全部）")
    parser.add_argument("--delay", type=float, default=None, help="API 调用延迟（秒）")
    parser.add_argument("--max-retries", type=int, default=None, help="单次生成 API 的重试次数（inner retry）")
    parser.add_argument("--max-correction-retries", type=int, default=3, help="对 rejected 的纠错重试次数（outer correction retry）")
    parser.add_argument("--max-tokens", type=int, default=None, help="最大生成 token（可选）")
    parser.add_argument("--temperature", type=float, default=None, help="温度（可选）")
    parser.add_argument("--show-stream", action="store_true", default=False, help="显示流式输出调试信息（谨慎使用）")
    args = parser.parse_args()

    from Short_CoT_Generate.config import Config as ShortConfig

    if args.max_tokens:
        ShortConfig.MAX_TOKENS = args.max_tokens
    if args.temperature is not None:
        ShortConfig.TEMPERATURE = args.temperature
    if args.show_stream:
        ShortConfig.SHOW_STREAM_DEBUG = True

    loader = DataLoader()
    generated: Dict[str, Any] = loader.load_json(args.input)
    rejected: Dict[str, Any] = loader.load_json(args.rejected)

    total = len(generated)
    end_idx = args.end if args.end is not None else total

    results: Dict[str, Any] = {}
    initial_correct = 0
    for k, item in generated.items():
        idx = _int_key(k)
        if idx < args.start or idx >= end_idx:
            continue
        rec = item.get("recommendation_decision", "")
        ans = item.get("answer", "")
        if check_decision_match(rec, ans):
            results[k] = item.copy()
            initial_correct += 1

    api_client = OllamaAPIClient()
    prompt_builder = CorrectPromptBuilder()
    processor = DataProcessor(api_client, prompt_builder)

    still_rejected: Dict[str, Any] = {}
    corrected = 0
    still_unmatched = 0

    rejected_keys = sorted(rejected.keys(), key=_int_key)
    for k in rejected_keys:
        idx = _int_key(k)
        if idx < args.start or idx >= end_idx:
            continue

        item = rejected[k]
        answer = item.get("answer", "")
        candidates = item.get("candidates", {}) or {}

        corrected_item, success, attempts_used = correct_one_rejected_item(
            item=item,
            processor=processor,
            prompt_builder=prompt_builder,
            candidates=candidates,
            answer=answer,
            idx=idx,
            max_correction_retries=args.max_correction_retries,
            max_api_retries=args.max_retries if args.max_retries is not None else ShortConfig.MAX_RETRIES,
            delay=args.delay,
            verbose=args.show_stream,
        )

        if success:
            results[k] = corrected_item
            corrected += 1
        else:
            still_rejected[k] = corrected_item
            still_unmatched += 1

    print("=" * 60)
    print("[Step3 完成] Short CoT")
    print(f"[统计] step2 rejected: {len(rejected)}")
    print(f"[统计] initial correct (kept): {initial_correct}")
    print(f"[统计] corrected from rejected: {corrected}")
    print(f"[统计] still_unmatched_after_correction: {still_unmatched}")
    print(f"[统计] final correct samples: {len(results)}")

    loader.save_json(results, args.output)

    still_out = args.output.replace(".json", "_rejected_still.json")
    loader.save_json(still_rejected, still_out)

    log_path = args.output.replace(".json", "_correct_log.txt")
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"input={args.input}\n")
            f.write(f"rejected_input={args.rejected}\n")
            f.write(f"output={args.output}\n")
            f.write(f"start={args.start}, end={end_idx}\n")
            f.write(f"initial_correct={initial_correct}\n")
            f.write(f"corrected={corrected}\n")
            f.write(f"still_unmatched={still_unmatched}\n")
            f.write(f"still_rejected_saved_to={still_out}\n")
    except Exception as e:
        print(f"[警告] 写入 correct log 失败: {e}")


if __name__ == "__main__":
    main()

