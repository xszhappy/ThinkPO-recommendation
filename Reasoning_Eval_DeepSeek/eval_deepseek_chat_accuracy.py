"""
调用 deepseek-chat API 评估测试集正确率（输入为 test_prompt_formatted.json）。

说明：
- 参考 Long_CoT_Generate 的 API 调用方式：只做“根据 prompt 生成回答”这一段
- 不做“根据 answer 生成长 CoT”的训练集构造逻辑，只做评测并计算正确率
- 匹配/判定口径对齐 eval_dpo_test.py（候选池最后一次点名 + 模糊兜底）

环境变量：
- DEEPSEEK_API_KEY：必填
- DEEPSEEK_API_BASE_URL：可选，默认 https://api.deepseek.com

输出：
- 本目录 results/ 下保存逐条结果与 metrics
"""

import os
import re
import json
import time
import argparse
import difflib
from datetime import datetime
from html import unescape
from typing import List, Dict, Any, Optional, Tuple

import requests


def load_test_data(path: str) -> List[Dict[str, Any]]:
    """
    兼容两种格式：
    - JSON list: [ {..}, {..}, ... ]
    - JSON dict: { "0": {..}, "1": {..}, ... }（项目根下 test_prompt_formatted.json 常见）
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        items: List[Tuple[int, Dict[str, Any]]] = []
        for k, v in data.items():
            try:
                ki = int(k)
            except Exception:
                continue
            if isinstance(v, dict):
                items.append((ki, v))
        items.sort(key=lambda x: x[0])
        return [v for _, v in items]
    raise ValueError(f"测试集 {path} 应该是 JSON 列表或 dict")


DEEPSEEK_LONGCOT_STYLE_EVAL_PROMPT_TEMPLATE = """You are a recommendation system. Based on the user's behavior history, analyze in detail and recommend the most suitable item from the candidate items.

User behavior history:
[history]

Candidate items:
[candidates]

Follow these steps for reasoning:
1. User Profile Understanding: Analyze the user's historical behavior to identify key preferences
2. Item Feature Analysis: Examine the attributes of each candidate item
3. Matching Logic Reasoning: Assess how well each item's features align with the user's preferences
4. Recommendation Decision: Determine the final recommendation based on the above reasoning.

OUTPUT FORMAT REQUIREMENTS:
- Use the exact step titles above (1-4)
- In step 4, you MUST include the COMPLETE and EXACT item name from the candidates list (character-by-character match)
- After step 4, add a final line strictly in the form:
Final Recommendation: <EXACT item name from candidates>
"""


def build_longcot_style_prompt(sample: Dict[str, Any]) -> str:
    """
    使用 Long_CoT_Generate 同款“分步推理模板”来构造 prompt，但输出改成评测友好的 Final Recommendation 行。
    输入样本需包含 history/candidates 字段（来自 test_prompt_formatted.json）。
    """
    history = sample.get("history", [])
    candidates = sample.get("candidates", {})

    if isinstance(history, list):
        history_str = "\n".join([f"{i+1}). {h}" for i, h in enumerate(history)])
    else:
        history_str = str(history)

    if isinstance(candidates, dict):
        # key 一般是 "1".."6"
        candidates_str = "\n".join([f"{k}). {v}" for k, v in candidates.items()])
    elif isinstance(candidates, list):
        # 如果已是 list[dict]，尽量提取 item_id/item_name
        parts = []
        for c in candidates:
            if isinstance(c, dict):
                cid = c.get("item_id", "")
                cn = c.get("item_name", "")
                parts.append(f"{cid}). {cn}")
        candidates_str = "\n".join(parts)
    else:
        candidates_str = str(candidates)

    prompt = DEEPSEEK_LONGCOT_STYLE_EVAL_PROMPT_TEMPLATE
    prompt = prompt.replace("[history]", history_str)
    prompt = prompt.replace("[candidates]", candidates_str)
    return prompt.strip()


def build_input(sample: Dict[str, Any], prompt_field: str) -> str:
    # 若存在 prompt 字段则直接使用（兼容 Reasoning_Eval 的 list 格式）
    text = sample.get(prompt_field)
    if isinstance(text, str) and text.strip():
        return text
    # 否则按 Long_CoT_Generate 风格，用 history + candidates 构造模板化 prompt
    return build_longcot_style_prompt(sample)


def get_label(sample: Dict[str, Any], label_field: str) -> str:
    label = sample.get(label_field, "")
    if not isinstance(label, str):
        label = str(label)
    return label.strip()


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = unescape(s)
    s = s.replace("\u00a0", " ").replace("&nbsp;", " ")
    s = s.lower()
    s = s.replace("®", " ")
    s = re.sub(r"[""\"'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def fuzzy_similarity(a: str, b: str) -> float:
    a_norm = normalize_text(a)
    b_norm = normalize_text(b)
    if not a_norm or not b_norm:
        return 0.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def extract_recommendation_span(full_text: str) -> str:
    if not full_text:
        return ""
    text = full_text.replace("\r\n", "\n")
    lower = text.lower()
    trigger_words = ["final recommendation", "recommend", "most suitable", "therefore"]
    best_pos = -1
    for tw in trigger_words:
        i = lower.rfind(tw)
        if i != -1 and i > best_pos:
            best_pos = i
    if best_pos == -1:
        return full_text.strip()
    tail = text[best_pos:]
    kept_lines: List[str] = []
    for line in tail.splitlines():
        kept_lines.append(line)
        if line.strip() == "":
            break
    return "\n".join(kept_lines).strip()


def extract_prediction_text(generated_text: str, marker: str = "Final Recommendation:") -> str:
    if not generated_text:
        return ""

    text = generated_text
    stripped = text.lstrip()
    if stripped.lower().startswith("### recommendation"):
        nl = stripped.find("\n")
        if nl != -1:
            text = stripped[nl + 1 :].strip()
        else:
            text = stripped.strip()

    markers = [
        marker,
        "Final recommendation:",
        "final recommendation:",
        "FINAL RECOMMENDATION:",
        "最终推荐：",
        "最终推荐:",
    ]

    pos = -1
    for m in markers:
        i = text.rfind(m)
        if i != -1:
            pos = i + len(m)
            break

    if pos == -1:
        return text.strip()

    sub = text[pos:].strip()
    for sep in ["\n", "<|im_end|>"]:
        cut = sub.find(sep)
        if cut != -1:
            sub = sub[:cut]
    return sub.strip()


def match_to_candidates(text: str, candidates: List[Dict[str, Any]], name_key: str, threshold: float) -> Tuple[Optional[Dict[str, Any]], float]:
    text_norm = normalize_text(text)
    if not text_norm:
        return None, 0.0

    best_cand: Optional[Dict[str, Any]] = None
    best_pos = -1
    for cand in candidates:
        cand_name = cand.get(name_key, "")
        cand_norm = normalize_text(cand_name)
        if not cand_norm:
            continue
        pos = text_norm.rfind(cand_norm)
        if pos != -1 and pos > best_pos:
            best_pos = pos
            best_cand = cand
    if best_cand is not None and best_pos != -1:
        return best_cand, 1.0

    best_cand = None
    best_score = 0.0
    for cand in candidates:
        cand_name = cand.get(name_key, "")
        score = fuzzy_similarity(text, cand_name)
        if score > best_score:
            best_score = score
            best_cand = cand
    if best_cand is not None and best_score >= threshold:
        return best_cand, best_score
    return None, 0.0


def deepseek_chat(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: int,
    retries: int,
) -> str:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            r.raise_for_status()
            j = r.json()
            return (j.get("choices", [{}])[0].get("message", {}) or {}).get("content", "") or ""
        except (requests.RequestException, ValueError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            break
    raise RuntimeError(f"DeepSeek API 调用失败：{last_err}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", type=str, default="../test_prompt_formatted.json")
    parser.add_argument("--prompt_field", type=str, default="prompt")
    parser.add_argument("--label_field", type=str, default="answer")
    parser.add_argument("--candidates_field", type=str, default="candidates")
    parser.add_argument("--candidate_name_key", type=str, default="item_name")
    parser.add_argument("--candidate_id_key", type=str, default="item_id")
    parser.add_argument("--pred_match_threshold", type=float, default=0.80)
    parser.add_argument("--same_item_threshold", type=float, default=0.90)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--show_examples",
        type=int,
        default=10,
        help="打印样例数：>0 打印前 N 条，0 不打印，<0 打印全部样本日志",
    )
    parser.add_argument(
        "--existing_results_path",
        type=str,
        default=None,
        help="已有 result JSON 文件路径，用于断点续跑（会在该文件基础上继续追加，并据此计算最终 metrics）",
    )

    # deepseek params
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)

    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "sk-20ee7b3f8aec4b5ba4c0b73a03c5a241").strip()
    if not api_key:
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")
    base_url = (args.base_url or os.environ.get("DEEPSEEK_API_BASE_URL") or "https://api.deepseek.com").strip()

    test_data = load_test_data(args.test_path)
    if args.max_samples is not None:
        test_data = test_data[: args.max_samples]

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1）决定 result 文件路径与已有记录（支持断点续跑）
    if args.existing_results_path:
        out_path = args.existing_results_path
        if os.path.isfile(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    existing_records: List[Dict[str, Any]] = json.load(f)
            except Exception:
                existing_records = []
        else:
            existing_records = []
    else:
        out_path = os.path.join(out_dir, f"deepseek_chat_{stamp}.json")
        existing_records = []

    metrics_path = os.path.join(
        out_dir,
        os.path.basename(out_path).rsplit(".", 1)[0] + "_metrics.json",
    )

    # 2）把已有记录按 index 建立映射，便于跳过已完成样本
    index_to_record: Dict[int, Dict[str, Any]] = {}
    for r in existing_records:
        try:
            idx_val = int(r.get("index", -1))
        except Exception:
            continue
        if idx_val >= 0 and idx_val not in index_to_record:
            index_to_record[idx_val] = r

    records: List[Dict[str, Any]] = []
    pair_correct = 0
    pred_in_pool_cnt = 0
    gt_in_pool_cnt = 0

    for idx, sample in enumerate(test_data):
        # 若已有对应 index 的记录，则直接复用，不再调用 API
        if idx in index_to_record:
            record = index_to_record[idx]
            records.append(record)
            # 复用已有记录时，同步累加统计
            if record.get("has_gt_in_pool"):
                gt_in_pool_cnt += 1
            if record.get("pred_in_pool"):
                pred_in_pool_cnt += 1
            if record.get("is_pair_correct"):
                pair_correct += 1
            if args.show_examples < 0 or idx < args.show_examples:
                short_pred = str(record.get("prediction_extracted", "")).replace("\n", " ")[:90]
                short_label = str(record.get("label", ""))[:90]
                print(f"[{idx+1}/{len(test_data)}] [RESUME] pair_correct={record.get('is_pair_correct')}, label={short_label}..., pred={short_pred}...")
            continue

        prompt_text = build_input(sample, args.prompt_field)
        label = get_label(sample, args.label_field)

        generated_text = deepseek_chat(
            prompt_text,
            api_key=api_key,
            base_url=base_url,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            retries=args.retries,
        )

        rec_span = extract_recommendation_span(generated_text)
        pred_text = extract_prediction_text(rec_span)

        raw_cands = sample.get(args.candidates_field)
        has_candidates = (
            isinstance(raw_cands, list) and len(raw_cands) > 0
        ) or (
            isinstance(raw_cands, dict) and len(raw_cands) > 0
        )

        gt_cand = None
        pred_cand = None
        gt_score = 0.0
        pred_score = 0.0
        has_gt_in_pool = False
        pred_in_pool = False
        is_pair_correct = False

        if has_candidates:
            if isinstance(raw_cands, list):
                candidates = raw_cands
            elif isinstance(raw_cands, dict):
                candidates = [{args.candidate_id_key: k, args.candidate_name_key: v} for k, v in raw_cands.items()]
            else:
                candidates = []

            gt_cand, gt_score = match_to_candidates(label, candidates, name_key=args.candidate_name_key, threshold=0.0)
            has_gt_in_pool = gt_cand is not None

            pred_cand, pred_score = match_to_candidates(
                generated_text, candidates, name_key=args.candidate_name_key, threshold=args.pred_match_threshold
            )
            pred_in_pool = pred_cand is not None

            if has_gt_in_pool:
                gt_in_pool_cnt += 1
            if pred_in_pool:
                pred_in_pool_cnt += 1

            if has_gt_in_pool and pred_in_pool:
                if args.candidate_id_key in gt_cand and args.candidate_id_key in pred_cand:
                    is_pair_correct = (gt_cand[args.candidate_id_key] == pred_cand[args.candidate_id_key])
                else:
                    is_pair_correct = (
                        fuzzy_similarity(gt_cand.get(args.candidate_name_key, ""), pred_cand.get(args.candidate_name_key, ""))
                        >= args.same_item_threshold
                    )

        if is_pair_correct:
            pair_correct += 1

        record = {
            "index": idx,
            "label": label,
            "prediction_raw": generated_text,
            "prediction_extracted": pred_text,
            "has_candidates": has_candidates,
            "has_gt_in_pool": has_gt_in_pool,
            "pred_in_pool": pred_in_pool,
            "is_pair_correct": is_pair_correct,
            "gt_cand": gt_cand,
            "pred_cand": pred_cand,
            "gt_score": gt_score,
            "pred_score": pred_score,
        }
        records.append(record)

        if args.show_examples < 0 or idx < args.show_examples:
            short_pred = pred_text.replace("\n", " ")[:90]
            short_label = label[:90]
            print(f"[{idx+1}/{len(test_data)}] pair_correct={is_pair_correct}, label={short_label}..., pred={short_pred}...")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    n = len(test_data) if len(test_data) > 0 else 1
    metrics = {
        "num_samples": len(test_data),
        "accuracy_candidates": pair_correct / n,
        "gt_in_pool_rate": gt_in_pool_cnt / n,
        "pred_in_pool_rate": pred_in_pool_cnt / n,
        "model": args.model,
        "base_url": base_url,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "results_path": out_path,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== Metrics ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

