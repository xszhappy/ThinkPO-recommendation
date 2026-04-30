"""
Evaluate DeepSeek API models on old/new recommendation test sets.

This script reuses the matching and metric logic from eval_base.py, while
replacing local generation with a DeepSeek-compatible chat completions API call.

Examples:
  python eval_ds.py --test_data_path ./test_prompt_for_eval_chatml.json --max_samples 10

  python eval_ds.py ^
    --test_data_paths ../test_prompt_formatted.json "../papers/home&kitchen/formatted/test_prompt_formatted.json" ^
    --dataset_names amazon_electronics home_kitchen

Environment:
  DEEPSEEK_API_KEY is required.
  DEEPSEEK_API_BASE_URL is optional. It can be either:
    - https://api.deepseek.com
    - https://api.deepseek.com/v1/chat/completions
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval_base import (  # noqa: E402
    compute_metrics_from_records,
    extract_prediction_text,
    extract_recommendation_span,
    fuzzy_similarity,
    get_label,
    match_to_candidates,
    normalize_text,
)

try:
    from Long_CoT_Generate.config import Config as LongCotConfig  # noqa: E402
except Exception:
    LongCotConfig = None  # type: ignore


DEFAULT_MODEL = getattr(LongCotConfig, "MODEL_NAME", "deepseek-v4-pro")
DEFAULT_BASE_URL = getattr(
    LongCotConfig,
    "DEEPSEEK_API_BASE_URL",
    os.getenv("DEEPSEEK_API_BASE_URL", "https://api.deepseek.com"),
)
DEFAULT_TEMPERATURE = float(getattr(LongCotConfig, "TEMPERATURE", 0.6))
DEFAULT_MAX_TOKENS = int(getattr(LongCotConfig, "MAX_TOKENS", 1024))
DEFAULT_TIMEOUT = int(getattr(LongCotConfig, "API_TIMEOUT", 120))
DEFAULT_RETRIES = int(getattr(LongCotConfig, "MAX_RETRIES", 3))
DEFAULT_REQUEST_DELAY = float(getattr(LongCotConfig, "API_DELAY", 0.0))
DEFAULT_THINKING_TYPE = getattr(LongCotConfig, "THINKING_TYPE", "disabled")
DEFAULT_REASONING_EFFORT = getattr(LongCotConfig, "REASONING_EFFORT", None)
DEFAULT_API_KEY = getattr(LongCotConfig, "DEEPSEEK_API_KEY", None)


def sort_key_for_str_int(k: Any) -> int:
    try:
        return int(k)
    except (TypeError, ValueError):
        return 10**9


def load_eval_data(path: str) -> List[Dict[str, Any]]:
    """
    Load either eval_base-style list data or raw formatted dict data.

    Supported formats:
    - list[dict] with prompt/answer/candidates
    - dict {"0": {"history": ..., "candidates": ..., "answer": ...}, ...}
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        if not all(isinstance(x, dict) for x in data):
            raise ValueError(f"{path} is a list, but not all entries are dicts.")
        return data

    if isinstance(data, dict):
        keys = sorted(data.keys(), key=sort_key_for_str_int)
        samples = [data[k] for k in keys if isinstance(data.get(k), dict)]
        if not samples:
            raise ValueError(f"{path} is a dict, but no dict samples were found.")
        return samples

    raise ValueError(f"Unsupported test data type in {path}: {type(data)}")


def build_prompt_from_history_candidates(
    sample: Dict[str, Any],
    candidates_field: str = "candidates",
) -> str:
    """Build the same plain recommendation prompt used by format_eval_data_from_test_prompt.py."""
    history = sample.get("history", [])
    candidates = sample.get(candidates_field, {})

    lines: List[str] = []
    lines.append("Based on the user's purchase history, recommend the most suitable item from the candidates.")
    lines.append("")

    lines.append("User's Purchase History:")
    if isinstance(history, list):
        for idx, item in enumerate(history, start=1):
            lines.append(f"{idx}. {item}")
    else:
        lines.append(str(history))
    lines.append("")

    lines.append("Candidate Items:")
    if isinstance(candidates, dict):
        for k in sorted(candidates.keys(), key=sort_key_for_str_int):
            lines.append(f"{k}. {candidates[k]}")
    elif isinstance(candidates, list):
        for idx, cand in enumerate(candidates, start=1):
            if isinstance(cand, dict):
                name = cand.get("item_name", cand.get("name", cand.get("title", "")))
                cid = cand.get("item_id", idx)
                lines.append(f"{cid}. {name}")
            else:
                lines.append(f"{idx}. {cand}")
    else:
        lines.append(str(candidates))
    lines.append("")

    lines.append("Please provide a detailed reasoning process and recommend the most suitable item.")
    return "\n".join(lines)


def build_api_input(
    sample: Dict[str, Any],
    prompt_field: str,
    candidates_field: str,
    strip_chatml: bool = True,
) -> str:
    text = sample.get(prompt_field)
    if isinstance(text, str) and text.strip():
        return strip_chatml_prompt(text) if strip_chatml else text
    return build_prompt_from_history_candidates(sample, candidates_field=candidates_field)


def strip_chatml_prompt(prompt: str) -> str:
    """
    Convert local Qwen ChatML-ish prompts into plain user content for API models.

    This keeps API requests clean while preserving the original task text.
    """
    text = prompt.strip()
    text = text.replace("<|im_start|>user\n", "")
    text = text.replace("<|im_start|>user", "")
    text = text.replace("<|im_end|>", "")
    text = text.replace("<|im_start|>assistant", "")
    return text.strip()


def normalize_api_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    if base_url.endswith("/v1"):
        return base_url + "/chat/completions"
    return base_url + "/v1/chat/completions"


def estimate_output_tokens(text: str) -> int:
    """Fallback token-ish length when API usage.completion_tokens is unavailable."""
    if not text:
        return 0
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def deepseek_chat_completion(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int,
    retries: int,
    retry_sleep: float,
    thinking_type: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    url = normalize_api_url(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if thinking_type:
        payload["thinking"] = {"type": thinking_type}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    last_error: Optional[BaseException] = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            return content or "", data
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_sleep * (2**attempt))
                continue
            break

    raise RuntimeError(f"DeepSeek API call failed after {retries + 1} attempt(s): {last_error}")


def coerce_candidates(
    raw_cands: Any,
    candidate_name_key: str,
    candidate_id_key: str,
) -> Tuple[bool, List[Dict[str, Any]]]:
    if isinstance(raw_cands, list) and raw_cands:
        return True, [c for c in raw_cands if isinstance(c, dict)]
    if isinstance(raw_cands, dict) and raw_cands:
        return True, [
            {candidate_id_key: k, candidate_name_key: v}
            for k, v in raw_cands.items()
        ]
    return False, []


def build_record(
    idx: int,
    sample: Dict[str, Any],
    generated_text: str,
    output_tokens_len: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    label = get_label(sample, args.label_field)
    rec_span = extract_recommendation_span(generated_text)
    pred_text = extract_prediction_text(rec_span)
    pred_text_norm = normalize_text(pred_text)
    label_norm = normalize_text(label)

    raw_cands = sample.get(args.candidates_field)
    has_candidates, candidates = coerce_candidates(
        raw_cands,
        candidate_name_key=args.candidate_name_key,
        candidate_id_key=args.candidate_id_key,
    )

    gt_cand = None
    pred_cand = None
    gt_score = 0.0
    pred_score = 0.0
    has_gt_in_pool = False
    pred_in_pool = False
    is_pair_correct = False
    direct_fuzzy_correct = False

    if has_candidates:
        gt_cand, gt_score = match_to_candidates(
            label,
            candidates,
            name_key=args.candidate_name_key,
            threshold=args.gt_match_threshold,
        )
        has_gt_in_pool = gt_cand is not None

        pred_cand, pred_score = match_to_candidates(
            generated_text,
            candidates,
            name_key=args.candidate_name_key,
            threshold=args.pred_match_threshold,
        )
        pred_in_pool = pred_cand is not None

        if has_gt_in_pool and pred_in_pool:
            if (
                isinstance(gt_cand, dict)
                and isinstance(pred_cand, dict)
                and args.candidate_id_key in gt_cand
                and args.candidate_id_key in pred_cand
            ):
                is_pair_correct = gt_cand[args.candidate_id_key] == pred_cand[args.candidate_id_key]
            else:
                is_pair_correct = (
                    fuzzy_similarity(
                        gt_cand.get(args.candidate_name_key, ""),
                        pred_cand.get(args.candidate_name_key, ""),
                    )
                    >= args.same_item_threshold
                )

        direct_fuzzy_correct = fuzzy_similarity(label, pred_text) >= args.same_item_threshold

    # Keep eval_base's convention: simple accuracy follows candidate-level correctness.
    is_simple_correct = is_pair_correct

    return {
        "index": idx,
        "label": label,
        "prediction_raw": generated_text,
        "output_tokens_len": output_tokens_len,
        "prediction_extracted": pred_text,
        "prediction_extracted_normalized": pred_text_norm,
        "label_normalized": label_norm,
        "is_simple_correct": is_simple_correct,
        "has_candidates": has_candidates,
        "has_gt_in_pool": has_gt_in_pool,
        "pred_in_pool": pred_in_pool,
        "is_pair_correct": is_pair_correct,
        "direct_fuzzy_correct": direct_fuzzy_correct,
        "gt_cand": gt_cand,
        "pred_cand": pred_cand,
        "gt_score": gt_score,
        "pred_score": pred_score,
    }


def load_existing_records(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            return [x for x in data["results"] if isinstance(x, dict)]
    except Exception as exc:
        print(f"[WARN] Failed to load existing records from {path}: {exc}")
    return []


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_name(text: str) -> str:
    text = os.path.splitext(os.path.basename(text))[0] if os.path.sep in text else text
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return text or "dataset"


def split_contiguous_indices(num_items: int, num_shards: int) -> List[List[int]]:
    """Split [0, num_items) into contiguous shards while preserving dataset order."""
    num_shards = max(1, int(num_shards))
    base = num_items // num_shards
    extra = num_items % num_shards
    shards: List[List[int]] = []
    start = 0
    for shard_id in range(num_shards):
        size = base + (1 if shard_id < extra else 0)
        end = start + size
        shards.append(list(range(start, end)))
        start = end
    return shards


def shard_output_path(result_path: str, shard_id: int) -> str:
    root, ext = os.path.splitext(result_path)
    ext = ext or ".json"
    return f"{root}_shard_{shard_id:02d}{ext}"


def records_to_index_map(records: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    by_index: Dict[int, Dict[str, Any]] = {}
    for record in records:
        try:
            idx = int(record.get("index", -1))
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            by_index[idx] = record
    return by_index


def evaluate_one_sample(
    idx: int,
    sample: Dict[str, Any],
    api_key: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    prompt = build_api_input(
        sample,
        prompt_field=args.prompt_field,
        candidates_field=args.candidates_field,
        strip_chatml=args.strip_chatml,
    )
    generated_text, api_response = deepseek_chat_completion(
        prompt=prompt,
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_sleep=args.retry_sleep,
        thinking_type=args.thinking_type,
        reasoning_effort=args.reasoning_effort,
    )
    usage = api_response.get("usage") if isinstance(api_response, dict) else {}
    output_tokens_len = int(usage.get("completion_tokens") or estimate_output_tokens(generated_text))

    record = build_record(
        idx=idx,
        sample=sample,
        generated_text=generated_text,
        output_tokens_len=output_tokens_len,
        args=args,
    )
    if args.save_api_usage:
        record["api_usage"] = usage
    if args.request_delay > 0:
        time.sleep(args.request_delay)
    return record


def evaluate_shard(
    shard_id: int,
    indices: List[int],
    test_data: List[Dict[str, Any]],
    range_offset: int,
    api_key: str,
    result_path: str,
    args: argparse.Namespace,
    initial_records: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Process one contiguous shard sequentially.

    Each shard owns its own result file. The merged result file is written only
    after all shards finish.
    """
    shard_path = shard_output_path(result_path, shard_id)
    shard_records_by_index = records_to_index_map(initial_records or [])
    completed_new = 0

    for idx in indices:
        global_idx = range_offset + idx
        if global_idx in shard_records_by_index:
            continue

        sample_attempt = 0
        while True:
            sample_attempt += 1
            try:
                print(
                    f"[shard {shard_id:02d}] "
                    f"[{global_idx + 1}] "
                    f"request start attempt={sample_attempt}"
                )
                record = evaluate_one_sample(
                    idx=global_idx,
                    sample=test_data[idx],
                    api_key=api_key,
                    args=args,
                )
                break
            except Exception as exc:
                if args.sample_max_attempts > 0 and sample_attempt >= args.sample_max_attempts:
                    raise RuntimeError(
                        f"Shard {shard_id:02d} failed permanently at sample index {global_idx} "
                        f"after {sample_attempt} attempt(s): {exc}"
                    ) from exc
                wait_seconds = min(args.sample_retry_sleep * sample_attempt, args.sample_retry_sleep_max)
                print(
                    f"[shard {shard_id:02d}] "
                    f"[{global_idx + 1}] "
                    f"API/sample error on attempt {sample_attempt}: {exc}. "
                    f"Retrying in {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)

        shard_records_by_index[global_idx] = record
        completed_new += 1

        short_label = str(record["label"])[:60]
        short_pred = str(record["prediction_extracted"]).replace("\n", " ")[:80]
        print(
            f"[shard {shard_id:02d}] "
            f"[{global_idx + 1}] "
            f"new={completed_new} "
            f"pair_correct={record['is_pair_correct']} "
            f"pred_in_pool={record['pred_in_pool']} "
            f"label={short_label} pred={short_pred}"
        )

        if completed_new % args.save_interval == 0:
            shard_records = [
                shard_records_by_index[range_offset + i]
                for i in indices
                if range_offset + i in shard_records_by_index
            ]
            save_json(shard_path, shard_records)

    shard_records = [
        shard_records_by_index[range_offset + i]
        for i in indices
        if range_offset + i in shard_records_by_index
    ]
    save_json(shard_path, shard_records)
    return shard_records


def evaluate_dataset(
    test_data_path: str,
    dataset_name: str,
    api_key: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    test_data = load_eval_data(test_data_path)
    if args.max_samples is not None:
        test_data = test_data[: args.max_samples]
    range_offset = 0
    if args.start or args.end is not None:
        start = max(0, int(args.start))
        end = len(test_data) if args.end is None else min(len(test_data), int(args.end))
        if start > end:
            raise ValueError(f"Invalid range: start={start}, end={end}")
        test_data = test_data[start:end]
        range_offset = start

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = args.save_results_path
    metrics_path = args.save_metrics_path
    if len(args.test_data_paths or []) > 1 or args.test_data_path is None:
        result_path = os.path.join(
            args.output_dir,
            f"eval_ds_{safe_name(dataset_name)}_results.json",
        )
        metrics_path = os.path.join(
            args.output_dir,
            f"eval_ds_{safe_name(dataset_name)}_metrics.json",
        )
    else:
        result_path = result_path or os.path.join(args.output_dir, "eval_ds_results.json")
        metrics_path = metrics_path or os.path.join(args.output_dir, "eval_ds_metrics.json")

    existing_final_records = load_existing_records(result_path if args.resume else None)
    final_records_by_index = records_to_index_map(existing_final_records)
    print(f"\n===== Evaluating {dataset_name} =====")
    print(f"Data: {test_data_path}")
    print(f"Samples: {len(test_data)}")
    print(f"Model: {args.model}")
    print(f"Results: {result_path}")

    shards = split_contiguous_indices(len(test_data), args.concurrency)
    shard_initial_records: List[List[Dict[str, Any]]] = []
    pending_shard_ids: List[int] = []
    for shard_id, indices in enumerate(shards):
        shard_path = shard_output_path(result_path, shard_id)
        shard_records = load_existing_records(shard_path if args.resume else None)
        shard_records_by_index = records_to_index_map(shard_records)
        for idx in indices:
            global_idx = range_offset + idx
            if global_idx in final_records_by_index and global_idx not in shard_records_by_index:
                shard_records_by_index[global_idx] = final_records_by_index[global_idx]
        shard_records_ordered = [
            shard_records_by_index[range_offset + idx]
            for idx in indices
            if range_offset + idx in shard_records_by_index
        ]
        shard_initial_records.append(shard_records_ordered)
        missing = [idx for idx in indices if range_offset + idx not in shard_records_by_index]
        if missing:
            pending_shard_ids.append(shard_id)
        print(
            f"Shard {shard_id:02d}: index {range_offset + indices[0] + 1 if indices else '-'}"
            f"-{range_offset + indices[-1] + 1 if indices else '-'}, "
            f"done={len(shard_records_ordered)}, pending={len(missing)}, "
            f"file={shard_path}"
        )

    if pending_shard_ids:
        print(
            f"Running {len(pending_shard_ids)} shard worker(s), "
            f"each sequential inside its own shard."
        )
        try:
            with ThreadPoolExecutor(max_workers=min(args.concurrency, len(pending_shard_ids))) as executor:
                future_to_shard = {
                    executor.submit(
                        evaluate_shard,
                        shard_id,
                        shards[shard_id],
                        test_data,
                        range_offset,
                        api_key,
                        result_path,
                        args,
                        shard_initial_records[shard_id],
                    ): shard_id
                    for shard_id in pending_shard_ids
                }
                for future in as_completed(future_to_shard):
                    shard_id = future_to_shard[future]
                    shard_records = future.result()
                    shard_initial_records[shard_id] = shard_records
                    print(f"Shard {shard_id:02d} finished: {len(shard_records)} records.")
        except KeyboardInterrupt:
            print("Interrupted. Shard files have been kept for resume; merged metrics were not recomputed.")
            raise
        except Exception:
            print("Error during shard evaluation. Shard files have been kept for resume; merged metrics were not recomputed.")
            traceback.print_exc()
            raise

    # Merge after all shard workers finish, preserving original test-set order.
    merged_by_index: Dict[int, Dict[str, Any]] = {}
    for shard_records in shard_initial_records:
        merged_by_index.update(records_to_index_map(shard_records))

    records = [
        merged_by_index[range_offset + idx]
        for idx in range(len(test_data))
        if range_offset + idx in merged_by_index
    ]
    if len(records) != len(test_data):
        raise RuntimeError(f"Only {len(records)}/{len(test_data)} records were completed for {dataset_name}.")

    metrics = compute_metrics_from_records(records)
    metrics.update(
        {
            "dataset_name": dataset_name,
            "test_data_path": test_data_path,
            "model": args.model,
            "base_url": args.base_url,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "results_path": result_path,
        }
    )
    save_json(result_path, records)
    save_json(metrics_path, metrics)

    print("\n=========== DeepSeek API Evaluation Result ==========")
    print(f"数据集: {dataset_name}")
    print(f"样本总数: {metrics['num_samples']}")
    print(f"包含候选池的样本数: {metrics['num_samples_with_candidates']}")
    print(f"候选匹配率（模型推荐命中候选池）: {metrics['candidate_match_rate'] * 100:.2f}%")
    print(f"正确率（在候选空间中判定同一物品）: {metrics['accuracy_candidates'] * 100:.2f}%")
    print(f"直接模糊正确率（label vs 推荐文本）: {metrics['direct_fuzzy_accuracy'] * 100:.2f}%")
    print(f"平均输出 tokens: {metrics.get('avg_output_tokens', 0.0):.2f}")
    print(f"[保存] 逐条结果: {result_path}")
    print(f"[保存] 整体指标: {metrics_path}")
    print("====================================================\n")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DeepSeek-v4-pro/deepseek-compatible API accuracy with eval_base metrics."
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="./test_prompt_for_eval_chatml.json",
        help="Single test dataset path. Supports list eval format or raw formatted dict format.",
    )
    parser.add_argument(
        "--test_data_paths",
        nargs="+",
        default=None,
        help="Multiple dataset paths, e.g. old and new datasets.",
    )
    parser.add_argument(
        "--dataset_names",
        nargs="+",
        default=None,
        help="Optional names for --test_data_paths. Must match number of paths.",
    )
    parser.add_argument("--prompt_field", type=str, default="prompt")
    parser.add_argument("--label_field", type=str, default="answer")
    parser.add_argument("--candidates_field", type=str, default="candidates")
    parser.add_argument("--candidate_name_key", type=str, default="item_name")
    parser.add_argument("--candidate_id_key", type=str, default="item_id")
    parser.add_argument("--gt_match_threshold", type=float, default=0.80)
    parser.add_argument("--pred_match_threshold", type=float, default=0.80)
    parser.add_argument("--same_item_threshold", type=float, default=0.90)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--start", type=int, default=0, help="Start index for single-process range evaluation.")
    parser.add_argument("--end", type=int, default=None, help="End index, exclusive, for single-process range evaluation.")
    parser.add_argument("--show_examples", type=int, default=10)
    parser.add_argument(
        "--strip_chatml",
        action="store_true",
        help="Strip ChatML tags before sending prompt. Default is to keep prompt unchanged.",
    )
    parser.add_argument("--keep_chatml", action="store_true", help=argparse.SUPPRESS)

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--base_url",
        type=str,
        default=os.getenv("DEEPSEEK_API_BASE_URL", DEFAULT_BASE_URL),
        help="DeepSeek base URL or full /v1/chat/completions endpoint. Defaults to Long_CoT_Generate.config.",
    )
    parser.add_argument("--api_key_env", type=str, default="DEEPSEEK_API_KEY")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--retry_sleep", type=float, default=1.5)
    parser.add_argument("--request_delay", type=float, default=DEFAULT_REQUEST_DELAY)
    parser.add_argument("--concurrency", type=int, default=1, help="Number of parallel API requests.")
    parser.add_argument(
        "--sample_max_attempts",
        type=int,
        default=0,
        help="Outer retries per sample after API retries fail. 0 means retry until success.",
    )
    parser.add_argument("--sample_retry_sleep", type=float, default=10.0)
    parser.add_argument("--sample_retry_sleep_max", type=float, default=120.0)
    parser.add_argument(
        "--thinking_type",
        type=str,
        default=DEFAULT_THINKING_TYPE,
        help="Optional API thinking type, e.g. disabled. Defaults to Long_CoT_Generate.config.",
    )
    parser.add_argument("--reasoning_effort", type=str, default=DEFAULT_REASONING_EFFORT)

    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--save_results_path", type=str, default=None)
    parser.add_argument("--save_metrics_path", type=str, default=None)
    parser.add_argument("--save_interval", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Resume from existing result file if present.")
    parser.add_argument("--save_api_usage", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.concurrency = max(1, int(args.concurrency))
    if args.keep_chatml:
        args.strip_chatml = False
    api_key = (os.getenv(args.api_key_env, "") or DEFAULT_API_KEY or "").strip()
    if not api_key:
        raise RuntimeError(f"Please set API key in environment variable {args.api_key_env}.")

    paths = args.test_data_paths or [args.test_data_path]
    if not paths or any(not p for p in paths):
        raise ValueError("No test data path was provided.")

    if args.dataset_names is not None and len(args.dataset_names) != len(paths):
        raise ValueError("--dataset_names must have the same length as --test_data_paths.")

    names = args.dataset_names or [safe_name(p) for p in paths]
    all_metrics = []
    for path, name in zip(paths, names):
        all_metrics.append(
            evaluate_dataset(
                test_data_path=path,
                dataset_name=name,
                api_key=api_key,
                args=args,
            )
        )

    if len(all_metrics) > 1:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = os.path.join(args.output_dir, f"eval_ds_summary_{timestamp}.json")
        save_json(summary_path, all_metrics)
        print(f"[保存] 多数据集汇总指标: {summary_path}")


if __name__ == "__main__":
    main()
