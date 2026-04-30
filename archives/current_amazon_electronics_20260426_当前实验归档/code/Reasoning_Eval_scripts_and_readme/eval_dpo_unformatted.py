"""
评估 DPO 模型在测试集上的效果。
用法与 eval_sft.py 一致，仅模型路径改为 DPO 的 final_checkpoint（base + DPO adapter）。
"""
import os
import sys
import re
import json
import argparse
import difflib
from html import unescape
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
from output_length_stats import (
    compute_output_length_stats_from_lengths,
    compute_output_length_bucket_accuracy,
    compute_length_correctness_relation,
)

try:
    from transformers import BitsAndBytesConfig
    from peft import PeftModel
    HAS_PEFT_BNB = True
except ImportError:
    BitsAndBytesConfig = None  # type: ignore
    PeftModel = None  # type: ignore
    HAS_PEFT_BNB = False


def load_test_data(path: str) -> List[Dict[str, Any]]:
    """加载测试数据，要求为 JSON list，每个元素是一个字典。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"测试集 {path} 应该是 JSON 列表 (list of dict)")
    return data


def build_input(sample: Dict[str, Any], prompt_field: str) -> str:
    """从样本中取出模型输入。"""
    text = sample.get(prompt_field)
    if not isinstance(text, str):
        raise ValueError(f"样本中找不到字段 '{prompt_field}'，或类型不是字符串：{sample.keys()}")
    return text


def get_label(sample: Dict[str, Any], label_field: str) -> str:
    """从样本中取出标签（正确推荐项）。"""
    label = sample.get(label_field, "")
    if not isinstance(label, str):
        label = str(label)
    return label.strip()


def extract_prediction_text(
    generated_text: str,
    marker: str = "Final Recommendation:",
) -> str:
    """从生成文本中抽取最终推荐结果。"""
    if not generated_text:
        return ""

    markers = [
        marker,
        "Final recommendation:",
        "final recommendation:",
        "FINAL RECOMMENDATION:",
        "最终推荐：",
        "最终推荐:",
    ]

    text = generated_text

    # 特例处理：如果开头就是 markdown 标题 "### Recommendation:"
    # 则直接跳过这一行，使用下一行开始的内容作为候选片段，
    # 避免只保留标题而丢掉真正的商品名行。
    stripped = text.lstrip()
    if stripped.lower().startswith("### recommendation"):
        nl = stripped.find("\n")
        if nl != -1:
            text = stripped[nl + 1 :].strip()
        else:
            text = stripped.strip()
    pos = -1
    for m in markers:
        i = text.rfind(m)
        if i != -1:
            pos = i + len(m)
            break

    if pos == -1:
        # 如果没有显式的 "Final Recommendation" 标记，
        # 退回使用整段生成文本做模糊匹配，而不是只取最后一行，
        # 这样即使模型把商品名写在中间句子里，也有机会被匹配到候选池。
        return text.strip()

    sub = text[pos:].strip()
    for sep in ["\n", "<|im_end|>"]:
        cut = sub.find(sep)
        if cut != -1:
            sub = sub[:cut]
    return sub.strip()


def normalize_text(s: str) -> str:
    """文本归一化。"""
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
    """基于 difflib 的简单模糊相似度 [0,1]。"""
    a_norm = normalize_text(a)
    b_norm = normalize_text(b)
    if not a_norm or not b_norm:
        return 0.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def match_to_candidates(
    text: str,
    candidates: List[Dict[str, Any]],
    name_key: str,
    threshold: float,
) -> (Optional[Dict[str, Any]], float):
    """
    将任意文本匹配到候选池：
    1. 先基于归一化后的子串关系做精确/半精确匹配；
    2. 再退回到模糊相似度匹配。
    """
    text_norm = normalize_text(text)
    if not text_norm:
        return None, 0.0

    # 第一步：从“后往前”找——谁最后一次在文本中被点名
    best_cand: Optional[Dict[str, Any]] = None
    best_pos: int = -1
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
        # 被明确点名过，视为强匹配
        return best_cand, 1.0

    # 第二步：回退到模糊匹配（未点名任何候选时）
    best_cand = None
    best_score: float = 0.0
    for cand in candidates:
        cand_name = cand.get(name_key, "")
        score = fuzzy_similarity(text, cand_name)
        if score > best_score:
            best_score = score
            best_cand = cand

    if best_cand is not None and best_score >= threshold:
        return best_cand, best_score
    return None, 0.0


def extract_recommendation_span(full_text: str) -> str:
    """
    从完整回答中，抽取更可能包含“最终推荐项”的那一段自然语言文本。
    策略（更接近人类阅读习惯）：
    1. 在全文中从后往前查找以下触发短语（不区分大小写）：
       - "final recommendation"
       - "recommend"
       - "most suitable"
       - "therefore"
    2. 取最后一次出现的位置，从该位置开始向后，直到遇到下一行的空行（只包含空白）或文本结尾为止，
       视为同一“推荐段落”（允许跨多行，例如 "### Recommendation:\\n**Item Name** ..."）。
    3. 若完全没有触发短语，则退回使用 full_text。
    """
    if not full_text:
        return ""

    text = full_text.replace("\r\n", "\n")
    lower = text.lower()

    trigger_words = [
        "final recommendation",
        "recommend",
        "most suitable",
        "therefore",
    ]

    best_pos = -1
    for tw in trigger_words:
        i = lower.rfind(tw)
        if i != -1 and i > best_pos:
            best_pos = i

    if best_pos == -1:
        return full_text.strip()

    tail = text[best_pos:]
    lines = tail.splitlines()
    kept_lines: List[str] = []
    for line in lines:
        kept_lines.append(line)
        if line.strip() == "":
            break

    return "\n".join(kept_lines).strip()


def load_dpo_model_and_tokenizer(
    base_model_path: str,
    dpo_model_path: str,
    use_4bit: bool = True,
):
    """
    加载 DPO 模型：
    - 先加载基础模型（与 SFT/DPO 训练时一致）
    - 再加载 DPO 的 LoRA adapter（final_checkpoint 已包含在 SFT 基础上的 DPO 更新）
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    quant_config = None
    if use_4bit and BitsAndBytesConfig is not None:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )

    model_kwargs = {
        "trust_remote_code": True,
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"Loading base model from: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)
    model.config.use_cache = False

    print(f"Loading tokenizer from: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    adapter_config = os.path.join(dpo_model_path, "adapter_config.json")
    if os.path.exists(adapter_config) and HAS_PEFT_BNB:
        print(f"Loading DPO LoRA adapter from: {dpo_model_path}")
        model = PeftModel.from_pretrained(model, dpo_model_path, is_trainable=False)
        print("DPO adapter loaded.")
    else:
        print(
            f"Warning: 没有找到 LoRA adapter（{adapter_config}），"
            f"或 peft/bitsandbytes 未安装，将仅使用基础模型进行评估。"
        )

    if quant_config is None:
        model.to(device)

    model.eval()
    return model, tokenizer, device


def compute_metrics_from_records(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """根据逐条样本记录重新计算整体指标。"""
    total = len(records)
    if total == 0:
        return {
            "num_samples": 0,
            "num_samples_with_candidates": 0,
            "simple_accuracy": 0.0,
            "recall": 0.0,
            "candidate_match_rate": 0.0,
            "accuracy_candidates": 0.0,
            "direct_fuzzy_accuracy": 0.0,
            "avg_output_tokens": 0.0,
            "output_tokens_min": 0,
            "output_tokens_max": 0,
            "output_tokens_hist": {},
            "output_tokens_hist_bin_size": 50,
            "output_tokens_bucket_simple_accuracy": {},
            "output_tokens_bucket_simple_count": {},
            "output_tokens_bucket_accuracy_bin_size": 50,
            **compute_length_correctness_relation([]),
        }

    simple_correct = sum(1 for r in records if r.get("is_simple_correct"))
    n_with_candidates = sum(1 for r in records if r.get("has_candidates"))
    gt_in_pool_count = sum(1 for r in records if r.get("has_gt_in_pool"))
    pred_in_pool_count = sum(1 for r in records if r.get("pred_in_pool"))
    pair_correct_count = sum(1 for r in records if r.get("is_pair_correct"))
    direct_fuzzy_correct_count = sum(1 for r in records if r.get("direct_fuzzy_correct"))

    simple_accuracy = simple_correct / total
    recall = gt_in_pool_count / n_with_candidates if n_with_candidates > 0 else 0.0
    candidate_match_rate = pred_in_pool_count / n_with_candidates if n_with_candidates > 0 else 0.0
    accuracy_candidates = pair_correct_count / n_with_candidates if n_with_candidates > 0 else 0.0
    direct_fuzzy_accuracy = direct_fuzzy_correct_count / total

    output_token_lens = [
        int(r["output_tokens_len"])
        for r in records
        if isinstance(r, dict) and "output_tokens_len" in r and str(r["output_tokens_len"]).strip() != ""
    ]
    length_stats = compute_output_length_stats_from_lengths(output_token_lens, bin_size=50)
    bucket_stats = compute_output_length_bucket_accuracy(records, bin_size=50)
    length_relation = compute_length_correctness_relation(records)

    return {
        "num_samples": total,
        "num_samples_with_candidates": n_with_candidates,
        "simple_accuracy": simple_accuracy,
        "recall": recall,
        "candidate_match_rate": candidate_match_rate,
        "accuracy_candidates": accuracy_candidates,
        "direct_fuzzy_accuracy": direct_fuzzy_accuracy,
        **length_stats,
        **bucket_stats,
        **length_relation,
    }


def evaluate_dpo(
    model,
    tokenizer,
    device: str,
    test_data: List[Dict[str, Any]],
    prompt_field: str = "prompt",
    label_field: str = "answer",
    candidates_field: str = "candidates",
    candidate_name_key: str = "item_name",
    candidate_id_key: str = "item_id",
    gt_match_threshold: float = 0.80,
    pred_match_threshold: float = 0.80,
    same_item_threshold: float = 0.90,
    max_new_tokens: int = 1024,
    max_samples: Optional[int] = None,
    show_examples: int = 20,
    start_index_offset: int = 0,
    save_results_path: Optional[str] = None,
    existing_records: Optional[List[Dict[str, Any]]] = None,
):
    """
    对 DPO 模型做评估（逻辑与 eval_sft 一致：逐条生成、实时写回、支持断点续跑）。
    """
    if max_samples is not None:
        test_data = test_data[:max_samples]

    example_records: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = list(existing_records) if existing_records else []

    for local_idx, sample in enumerate(test_data):
        idx = start_index_offset + local_idx
        prompt_text = build_input(sample, prompt_field)
        label = get_label(sample, label_field)

        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        output_tokens_len = len(
            tokenizer(
                generated_text,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            ).get("input_ids", [])
        )
        # 先从生成文本中抽取更可能包含“最终推荐”的语句片段
        rec_span = extract_recommendation_span(generated_text)
        pred_text = extract_prediction_text(rec_span)
        pred_text_norm = normalize_text(pred_text)
        label_norm = normalize_text(label)
        
        # simple_correct 初始为 False，后面在基于候选匹配时再更新
        is_simple_correct = False

        raw_cands = sample.get(candidates_field)
        has_candidates = (
            isinstance(raw_cands, list) and len(raw_cands) > 0
        ) or (
            isinstance(raw_cands, dict) and len(raw_cands) > 0
        )
        has_gt_in_pool = False
        pred_in_pool = False
        is_pair_correct = False
        direct_fuzzy_correct = False
        gt_cand = None
        pred_cand = None
        gt_score = 0.0
        pred_score = 0.0

        if has_candidates:
            if isinstance(raw_cands, list):
                candidates = raw_cands
            elif isinstance(raw_cands, dict):
                candidates = [
                    {candidate_id_key: k, candidate_name_key: v}
                    for k, v in raw_cands.items()
                ]
            else:
                candidates = []

            gt_cand, gt_score = match_to_candidates(
                label,
                candidates,
                name_key=candidate_name_key,
                threshold=gt_match_threshold,
            )
            has_gt_in_pool = gt_cand is not None

            # 匹配时使用生成文本，从后往前寻找最后一次被点名的候选
            pred_cand, pred_score = match_to_candidates(
                generated_text,
                candidates,
                name_key=candidate_name_key,
                threshold=pred_match_threshold,
            )
            pred_in_pool = pred_cand is not None

            if has_gt_in_pool and pred_in_pool:
                if (
                    isinstance(gt_cand, dict)
                    and isinstance(pred_cand, dict)
                    and candidate_id_key in gt_cand
                    and candidate_id_key in pred_cand
                ):
                    is_pair_correct = (gt_cand[candidate_id_key] == pred_cand[candidate_id_key])
                else:
                    is_pair_correct = (
                        fuzzy_similarity(
                            gt_cand.get(candidate_name_key, ""),
                            pred_cand.get(candidate_name_key, ""),
                        )
                        >= same_item_threshold
                    )

                # simple_correct：最终识别出的候选是否等于标签候选
                is_simple_correct = is_pair_correct

            direct_fuzzy_correct = (
                fuzzy_similarity(label, pred_text) >= same_item_threshold
            )

        record = {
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
        all_records.append(record)

        if save_results_path:
            with open(save_results_path, "w", encoding="utf-8") as f:
                json.dump(all_records, f, ensure_ascii=False, indent=2)

        if len(example_records) < show_examples:
            example_records.append(record)

        short_label = (label[:60] + "...") if len(label) > 60 else label
        short_pred = (pred_text[:80] + "...") if len(pred_text) > 80 else pred_text
        print(
            f"[{idx + 1}/{len(test_data)}] "
            f"simple_correct={is_simple_correct}, "
            f"pair_correct={is_pair_correct}, "
            f"label={short_label}, pred={short_pred}"
        )

    return example_records, all_records


def main():
    parser = argparse.ArgumentParser(description="评估 DPO 模型在测试集上的效果（正确率+生成详情）")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="../models/Qwen2.5-7B-Instruct",
        help="基础模型路径（与 DPO 训练时一致）",
    )
    parser.add_argument(
        "--dpo_model_path",
        type=str,
        default="../models/dpo_qwen2.5_7b/final_checkpoint_1epoch_sft",
        help="DPO LoRA 模型路径（例如 dpo.py 保存的 final_checkpoint 文件夹）",
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="./test_prompt_for_eval_chatml.json",
        help="测试集路径（JSON list）",
    )
    parser.add_argument(
        "--prompt_field",
        type=str,
        default="prompt",
        help="测试集中作为模型输入的字段名",
    )
    parser.add_argument(
        "--label_field",
        type=str,
        default="answer",
        help="测试集中的标签字段名（正确推荐项）",
    )
    parser.add_argument(
        "--candidates_field",
        type=str,
        default="candidates",
        help="测试集中候选池字段名",
    )
    parser.add_argument(
        "--candidate_name_key",
        type=str,
        default="item_name",
        help="候选字典中表示物品名称的 key",
    )
    parser.add_argument(
        "--candidate_id_key",
        type=str,
        default="item_id",
        help="候选字典中表示物品 ID 的 key",
    )
    parser.add_argument(
        "--gt_match_threshold",
        type=float,
        default=0.80,
        help="标注答案与候选名称的模糊匹配阈值",
    )
    parser.add_argument(
        "--pred_match_threshold",
        type=float,
        default=0.80,
        help="模型最终推荐与候选名称的模糊匹配阈值",
    )
    parser.add_argument(
        "--same_item_threshold",
        type=float,
        default=0.90,
        help="在候选维度判断同一物品的相似度阈值",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="用于评估的最大样本数（None 表示全部）",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="生成时的最大新 token 数",
    )
    parser.add_argument(
        "--show_examples",
        type=int,
        default=20,
        help="打印多少条生成详情样本",
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        help="是否使用 4-bit 量化加载模型",
    )
    parser.add_argument(
        "--save_results_path",
        type=str,
        default="./results/eval_dpo_results_1epoch_sft.json",
        help="评估结果保存路径（逐条 JSON，实时写入）",
    )
    parser.add_argument(
        "--save_metrics_path",
        type=str,
        default="./results/eval_dpo_metrics_1epoch_sft.json",
        help="整体评估指标保存路径",
    )

    args = parser.parse_args()

    print(f"Loading test data from: {args.test_data_path}")
    test_data = load_test_data(args.test_data_path)
    print(f"Total test samples: {len(test_data)}")

    existing_records: List[Dict[str, Any]] = []
    start_index_offset = 0
    if args.save_results_path and os.path.exists(args.save_results_path):
        try:
            with open(args.save_results_path, "r", encoding="utf-8") as f:
                prev_data = json.load(f)
            if isinstance(prev_data, list):
                existing_records = prev_data
            elif isinstance(prev_data, dict) and isinstance(prev_data.get("results"), list):
                existing_records = prev_data["results"]
            start_index_offset = len(existing_records)
            if start_index_offset > 0:
                print(f"Loaded {start_index_offset} existing results from {args.save_results_path}, "
                      f"will resume from index {start_index_offset}.")
        except Exception as e:
            print(f"Warning: Failed to load existing results: {e}")
            existing_records = []
            start_index_offset = 0

    if start_index_offset >= len(test_data):
        print("All samples already evaluated. Nothing to do.")
        all_records = existing_records
        metrics = compute_metrics_from_records(all_records)
        examples = existing_records[:min(len(existing_records), 20)]
    else:
        remaining_data = test_data[start_index_offset:]

        model, tokenizer, device = load_dpo_model_and_tokenizer(
            base_model_path=args.base_model_path,
            dpo_model_path=args.dpo_model_path,
            use_4bit=args.use_4bit,
        )

        examples_new, all_records = evaluate_dpo(
            model=model,
            tokenizer=tokenizer,
            device=device,
            test_data=remaining_data,
            prompt_field=args.prompt_field,
            label_field=args.label_field,
            candidates_field=args.candidates_field,
            candidate_name_key=args.candidate_name_key,
            candidate_id_key=args.candidate_id_key,
            gt_match_threshold=args.gt_match_threshold,
            pred_match_threshold=args.pred_match_threshold,
            same_item_threshold=args.same_item_threshold,
            max_new_tokens=args.max_new_tokens,
            max_samples=args.max_samples,
            show_examples=args.show_examples,
            start_index_offset=start_index_offset,
            save_results_path=args.save_results_path,
            existing_records=existing_records,
        )

        metrics = compute_metrics_from_records(all_records)
        examples = examples_new if examples_new else existing_records[:min(len(existing_records), 20)]

    print("\n=========== DPO Evaluation Result ==========")
    print(f"样本总数: {metrics['num_samples']}")
    print(f"包含候选池的样本数: {metrics['num_samples_with_candidates']}")
    print(f"简单准确率（label in prediction_extracted）: {metrics['simple_accuracy'] * 100:.2f}%")
    print(f"召回率（标注可被候选覆盖）: {metrics['recall'] * 100:.2f}%")
    print(f"候选匹配率（模型推荐命中候选池）: {metrics['candidate_match_rate'] * 100:.2f}%")
    print(f"正确率（在候选空间中判定同一物品）: {metrics['accuracy_candidates'] * 100:.2f}%")
    print(f"直接模糊正确率（label vs 推荐文本）: {metrics['direct_fuzzy_accuracy'] * 100:.2f}%")
    pr = metrics.get("pearson_r_length_vs_correct")
    pr_s = f"{pr:.4f}" if isinstance(pr, (int, float)) and pr is not None else "n/a"
    print(f"输出长度 vs 简单正确 Pearson r: {pr_s}")
    print(
        f"平均输出 tokens（正确/错误）: "
        f"{metrics.get('avg_output_tokens_when_correct', 0.0):.1f} / "
        f"{metrics.get('avg_output_tokens_when_incorrect', 0.0):.1f}"
    )
    q_acc = metrics.get("output_tokens_quartile_simple_accuracy") or {}
    q_rng = metrics.get("output_tokens_quartile_token_range") or {}
    if q_acc:
        parts = [f"{k}({q_rng.get(k, '')})={v * 100:.1f}%" for k, v in sorted(q_acc.items())]
        print("按输出长度四分位简单正确率: " + ", ".join(parts))
    print("============================================\n")

    if args.save_metrics_path:
        with open(args.save_metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[保存] 整体评估指标已保存到: {args.save_metrics_path}")

    print("------ Example Generations ------")
    for ex in examples:
        print(f"\n[Sample #{ex['index']}]")
        print(f"简单匹配是否正确: {ex['is_simple_correct']}")
        print(f"候选召回(has_gt_in_pool): {ex['has_gt_in_pool']}, "
              f"候选匹配(pred_in_pool): {ex['pred_in_pool']}, "
              f"候选级正确(is_pair_correct): {ex['is_pair_correct']}")
        print(f"直接模糊正确(direct_fuzzy_correct): {ex['direct_fuzzy_correct']}")
        print(f"Label: {ex['label']}")
        print(f"Prediction (extracted): {ex['prediction_extracted']}")
        print(f"Prediction (normalized): {ex['prediction_extracted_normalized']}")
        print(f"Label (normalized): {ex['label_normalized']}")
        print("Prediction (raw):")
        print(ex["prediction_raw"])
        print("-" * 40)


if __name__ == "__main__":
    main()
