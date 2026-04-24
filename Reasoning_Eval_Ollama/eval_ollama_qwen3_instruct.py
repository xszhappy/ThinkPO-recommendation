"""
使用 Ollama 的 Qwen3-Instruct 评估测试集正确率（对齐 eval_dpo_test.py 的口径）。

输入：
- 默认读取 ../test_prompt_formatted.json（即项目根下的 test_prompt_formatted.json）
  数据格式与 Reasoning_Eval/eval_dpo_test.py 一致：每条包含 prompt/answer/candidates 等字段。

输出：
- 会在本目录下自动创建 results/ 子目录
- 保存逐条 record 到 JSON，并打印整体 metrics

前置：
- 已安装并启动 Ollama（默认 http://localhost:11434）
- 已拉取模型（默认 qwen3:instruct，可用 --model 覆盖）

示例（PowerShell）：
  python .\Reasoning_Eval_Ollama\eval_ollama_qwen3_instruct.py --max_samples 200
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
from urllib import request
from urllib.error import URLError, HTTPError


def load_test_data(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"测试集 {path} 应该是 JSON 列表 (list of dict)")
    return data


def build_input(sample: Dict[str, Any], prompt_field: str) -> str:
    text = sample.get(prompt_field)
    if not isinstance(text, str):
        raise ValueError(f"样本中找不到字段 '{prompt_field}'，或类型不是字符串：{sample.keys()}")
    return text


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
    """
    与 eval_dpo_test.py 保持一致：从后往前找触发词，然后保留到下一空行为止。
    """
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

    # 1) 从后往前：最后一次点名的候选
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

    # 2) 兜底：模糊匹配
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


def ollama_generate(
    prompt: str,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    num_predict: int,
    seed: int,
    timeout: int,
    retries: int,
) -> str:
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
            "seed": seed,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = request.Request(url, data=data, headers=headers, method="POST")
            with request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            j = json.loads(body)
            return j.get("response", "") or ""
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            break
    raise RuntimeError(f"Ollama 调用失败：{last_err}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", type=str, default="./test_prompt_formatted.json")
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

    # ollama params
    parser.add_argument("--base_url", type=str, default="http://localhost:11434")
    parser.add_argument("--model", type=str, default="qwen3:instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_predict", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retries", type=int, default=2)

    args = parser.parse_args()

    test_data = load_test_data(args.test_path)
    if args.max_samples is not None:
        test_data = test_data[: args.max_samples]

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"ollama_qwen3_instruct_{stamp}.json")
    metrics_path = os.path.join(out_dir, f"ollama_qwen3_instruct_{stamp}_metrics.json")

    records: List[Dict[str, Any]] = []
    pair_correct = 0
    pred_in_pool_cnt = 0
    gt_in_pool_cnt = 0

    for idx, sample in enumerate(test_data):
        prompt_text = build_input(sample, args.prompt_field)
        label = get_label(sample, args.label_field)

        generated_text = ollama_generate(
            prompt_text,
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            num_predict=args.num_predict,
            seed=args.seed,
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

        # 增量写盘，防中断
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    n = len(test_data) if len(test_data) > 0 else 1
    metrics = {
        "num_samples": len(test_data),
        "accuracy_candidates": pair_correct / n,
        "gt_in_pool_rate": gt_in_pool_cnt / n,
        "pred_in_pool_rate": pred_in_pool_cnt / n,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_predict": args.num_predict,
        "seed": args.seed,
        "results_path": out_path,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== Metrics ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

