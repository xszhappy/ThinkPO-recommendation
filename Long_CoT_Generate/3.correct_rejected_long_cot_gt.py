"""
Long CoT：Step3 使用 answer 对 Step2 的 rejected 进行纠错并与原先 correct 合并

输出：
- train_long_cot_gt.json：仅包含最终正确样本（先前 correct + 订正成功的 rejected）
- train_long_cot_gt_rejected_still.json：订正后仍不匹配的数据（用于排查）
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

from Long_CoT_Generate.data_loader import DataLoader
from Long_CoT_Generate.matching_utils import check_decision_match
from Long_CoT_Generate.correct_utils import CorrectPromptBuilder, correct_one_rejected_item
from Long_CoT_Generate.api_client import DeepSeekAPIClient
from Long_CoT_Generate.data_processor import DataProcessor


def _int_key(k: str) -> int:
    try:
        return int(k)
    except Exception:
        return 10**18


def main():
    parser = argparse.ArgumentParser(description="Long CoT Step3：纠错 rejected 并合并为 train_long_cot_gt.json")
    parser.add_argument("--input", "-i", type=str, default="train_long_cot.json", help="Step1 输出文件")
    parser.add_argument(
        "--rejected",
        "-r",
        type=str,
        default="train_long_cot_gt_rejected.json",
        help="Step2 输出的 rejected 文件",
    )
    parser.add_argument("--output", "-o", type=str, default="train_long_cot_gt.json", help="最终输出文件")
    parser.add_argument("--start", type=int, default=0, help="起始索引（按 key 的数值过滤）")
    parser.add_argument("--end", type=int, default=None, help="结束索引（默认处理全部）")
    parser.add_argument("--delay", type=float, default=None, help="API 调用延迟（秒）")
    parser.add_argument("--max-retries", type=int, default=None, help="单次生成 API 的重试次数（inner retry）")
    parser.add_argument("--max-correction-retries", type=int, default=3, help="对 rejected 的纠错重试次数（outer correction retry）")
    parser.add_argument("--max-tokens", type=int, default=None, help="最大生成 token（可选）")
    parser.add_argument("--temperature", type=float, default=None, help="温度（可选）")
    parser.add_argument("--show-stream", action="store_true", default=False, help="显示流式输出调试信息（谨慎使用）")
    args = parser.parse_args()

    # 按现有配置的方式：如果传入 max_tokens/temperature，则覆盖 Config
    from Long_CoT_Generate.config import Config as LongConfig

    if args.max_tokens:
        LongConfig.MAX_TOKENS = args.max_tokens
    if args.temperature is not None:
        LongConfig.TEMPERATURE = args.temperature

    if args.show_stream:
        LongConfig.SHOW_STREAM_DEBUG = True

    loader = DataLoader()
    generated: Dict[str, Any] = loader.load_json(args.input)
    rejected: Dict[str, Any] = loader.load_json(args.rejected)

    total = len(generated)
    end_idx = args.end if args.end is not None else total

    # 初始化结果：保留原先 correct 样本
    if os.path.exists(args.output):
        results: Dict[str, Any] = loader.load_json(args.output)
        print(f"[Resume] loaded existing gt samples: {len(results)} from {args.output}", flush=True)
    else:
        results: Dict[str, Any] = {}
    initial_correct = 0
    for k, item in generated.items():
        idx = _int_key(k)
        if idx < args.start or idx >= end_idx:
            continue
        rec = item.get("recommendation_decision", "")
        ans = item.get("answer", "")
        if check_decision_match(rec, ans):
            if k not in results:
                results[k] = item.copy()
            initial_correct += 1

    # 初始化纠错组件
    api_client = DeepSeekAPIClient()
    prompt_builder = CorrectPromptBuilder()
    processor = DataProcessor(api_client, prompt_builder)

    # 订正 rejected
    still_rejected: Dict[str, Any] = {}
    corrected = 0
    still_unmatched = 0
    still_out = args.output.replace(".json", "_rejected_still.json")
    log_path = args.output.replace(".json", "_correct_log.txt")

    def write_progress_log():
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(f"input={args.input}\n")
                f.write(f"rejected_input={args.rejected}\n")
                f.write(f"output={args.output}\n")
                f.write(f"start={args.start}, end={end_idx}\n")
                f.write(f"initial_correct={initial_correct}\n")
                f.write(f"corrected={corrected}\n")
                f.write(f"still_unmatched={still_unmatched}\n")
                f.write(f"final_correct_so_far={len(results)}\n")
                f.write(f"still_rejected_saved_to={still_out}\n")
        except Exception as e:
            print(f"[Warning] failed to write progress log: {e}", flush=True)

    write_progress_log()
    print("=" * 60, flush=True)
    print("[Step3 Start] Long CoT correction", flush=True)
    print(f"[Input] generated={len(generated)}, rejected={len(rejected)}", flush=True)
    print(f"[Init] kept initial correct samples: {initial_correct}", flush=True)
    print(f"[Resume] current gt samples before correction: {len(results)}", flush=True)

    # 仅纠错 Step2 导出的 rejected（并在 start/end 范围过滤）
    rejected_keys = sorted(rejected.keys(), key=_int_key)
    eligible_rejected_keys = [
        k for k in rejected_keys
        if args.start <= _int_key(k) < end_idx
    ]
    total_to_correct = len(eligible_rejected_keys)
    processed_rejected = 0

    for k in eligible_rejected_keys:
        idx = _int_key(k)

        if k in results:
            processed_rejected += 1
            print(
                f"[Skip] {processed_rejected}/{total_to_correct} id={k} "
                f"already_in_gt gt={len(results)}",
                flush=True,
            )
            continue

        item = rejected[k]
        answer = item.get("answer", "")
        candidates = item.get("candidates", {}) or {}

        processed_rejected += 1
        print(
            f"[Correct] {processed_rejected}/{total_to_correct} id={k} "
            f"corrected={corrected} still={still_unmatched} gt={len(results)}",
            flush=True,
        )

        corrected_item, success, attempts_used = correct_one_rejected_item(
            item=item,
            processor=processor,
            prompt_builder=prompt_builder,
            candidates=candidates,
            answer=answer,
            idx=idx,
            max_correction_retries=args.max_correction_retries,
            max_api_retries=args.max_retries if args.max_retries is not None else LongConfig.MAX_RETRIES,
            delay=args.delay,
            verbose=False,
        )

        if success:
            results[k] = corrected_item
            corrected += 1
            loader.save_json(results, args.output)
            write_progress_log()
            print(
                f"[Success] id={k} attempts={attempts_used} "
                f"gt_saved={len(results)} output={args.output}",
                flush=True,
            )
        else:
            still_rejected[k] = corrected_item
            still_unmatched += 1
            loader.save_json(still_rejected, still_out)
            write_progress_log()
            print(
                f"[Still rejected] id={k} attempts={attempts_used} "
                f"still_saved={len(still_rejected)} output={still_out}",
                flush=True,
            )

    # 计算最终 accuracy
    total_final = len(results)
    print("=" * 60)
    print("[Step3 完成] Long CoT")
    print(f"[统计] step2 rejected: {len(rejected)}")
    print(f"[统计] initial correct (kept): {initial_correct}")
    print(f"[统计] corrected from rejected: {corrected}")
    print(f"[统计] still_unmatched_after_correction: {still_unmatched}")
    print(f"[统计] final correct samples: {total_final}")

    loader.save_json(results, args.output)

    loader.save_json(still_rejected, still_out)

    write_progress_log()


if __name__ == "__main__":
    # 确保能从当前目录直接运行
    main()

