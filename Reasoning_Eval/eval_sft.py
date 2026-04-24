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
    """
    从样本中取出模型输入。
    默认假设 test_prompt_formatted.json 里已经是 ChatML 格式，
    比如字段名为 'prompt' 或 'text'。
    """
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
    """
    从生成文本中抽取最终推荐结果：
    - 优先在 'Final Recommendation:' 或其它约定标记后面截取一行
    - 如果找不到，就退化为最后一行文本（用于后续模糊匹配）
    """
    if not generated_text:
        return ""

    # 支持多个标记，兼容中英文与大小写
    markers = [
        marker,
        "Final recommendation:",
        "final recommendation:",
        "FINAL RECOMMENDATION:",
        "最终推荐：",
        "最终推荐:",
    ]

    text = generated_text
    pos = -1
    for m in markers:
        i = text.rfind(m)  # 取最后一个，防止前面中间过程出现
        if i != -1:
            pos = i + len(m)
            break

    if pos == -1:
        # 没找到标记，就退化为全文最后一行
        return text.strip().splitlines()[-1].strip()

    sub = text[pos:].strip()
    # 只取到下一行或 ChatML 结束标记之前
    for sep in ["\n", "<|im_end|>"]:
        cut = sub.find(sep)
        if cut != -1:
            sub = sub[:cut]
    return sub.strip()


def normalize_text(s: str) -> str:
    """
    文本归一化：
    - 统一解码所有 HTML 实体（&quot; &amp; &apos; &lt; &gt; &reg; 等）
    - 处理不间断空格 / HTML 空格
    - 小写化、去除常见引号/符号、折叠空白
    """
    if s is None:
        return ""

    # 1) HTML 实体解码
    s = unescape(s)

    # 2) 处理不间断空格和常见 HTML 空格
    s = s.replace("\u00a0", " ").replace("&nbsp;", " ")

    # 3) 全部小写
    s = s.lower()

    # 4) 去掉常见引号、注册符号等干扰字符
    s = s.replace("®", " ")
    s = re.sub(r"[“”\"'`]", "", s)

    # 5) 折叠多余空白
    s = re.sub(r"\s+", " ", s)

    return s.strip()


def fuzzy_similarity(a: str, b: str) -> float:
    """
    基于 difflib 的简单模糊相似度 [0,1]，用于宽松的候选/答案匹配。
    """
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
    将任意文本模糊匹配到候选池：
    - 返回 (best_candidate, best_score)
    - 若 best_score < threshold，则返回 (None, 0.0)
    """
    best_cand: Optional[Dict[str, Any]] = None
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


def load_sft_model_and_tokenizer(
    base_model_path: str,
    sft_model_path: str,
    use_4bit: bool = True,
):
    """
    加载 SFT 模型：
    - 先加载基础模型
    - 再加载 LoRA adapter（如果存在且 peft/bitsandbytes 可用）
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
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"Loading base model from: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)
    model.config.use_cache = False

    # 加载 tokenizer
    print(f"Loading tokenizer from: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 如果有 SFT adapter，并且 peft 可用，则加载 LoRA
    adapter_config = os.path.join(sft_model_path, "adapter_config.json")
    if os.path.exists(adapter_config) and HAS_PEFT_BNB:
        print(f"Loading SFT LoRA adapter from: {sft_model_path}")
        model = PeftModel.from_pretrained(model, sft_model_path, is_trainable=False)
        print("SFT adapter loaded.")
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
    """
    根据逐条样本记录（results）重新计算整体指标。
    这样在断点续跑时，可以直接用已有记录 + 新记录统一统计。
    """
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


def evaluate_sft(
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
    对 SFT 模型做评估（可从断点续跑，并在每条样本后立即将全量结果写回 JSON 文件）：
    - 评估剩余样本，并与已有记录合并
    - 每条样本生成后立刻把当前 all_records 以 JSON 数组形式写入 save_results_path，方便实时查看
    - 返回本轮的若干示例记录和合并后的 all_records
    """
    if max_samples is not None:
        test_data = test_data[:max_samples]

    example_records: List[Dict[str, Any]] = []  # 仅用于终端展示的若干条样本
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
                do_sample=False,  # 评估时使用贪心/beam 搜索，避免随机性
                num_beams=1,
                # 显式重置采样相关参数为默认值，避免 do_sample=False 时的 UserWarning
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                pad_token_id=tokenizer.eos_token_id,
            )

        # 只截取新生成的部分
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
        pred_text = extract_prediction_text(generated_text)
        # 归一化后的文本，可选用于直接模糊比对
        pred_text_norm = normalize_text(pred_text)
        label_norm = normalize_text(label)

        # 1) 简单准确率：label 子串出现在抽取的 prediction 中
        is_simple_correct = label != "" and (label in pred_text)

        # 2) 候选/召回/正确率评估（如果样本里有候选池）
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
            # 统一把 candidates 转成 list[dict] 形式：
            # - 如果原本就是 list[dict]，直接使用
            # - 如果是 dict[id -> name]（当前 test_prompt_for_eval_chatml.json 的形式），
            #   则转换成 [{'item_id': k, 'item_name': v}, ...]
            if isinstance(raw_cands, list):
                candidates = raw_cands
            elif isinstance(raw_cands, dict):
                candidates = [
                    {candidate_id_key: k, candidate_name_key: v}
                    for k, v in raw_cands.items()
                ]
            else:
                candidates = []
            # 2.1 Ground Truth -> 候选池（召回）
            gt_cand, gt_score = match_to_candidates(
                label,
                candidates,
                name_key=candidate_name_key,
                threshold=gt_match_threshold,
            )
            has_gt_in_pool = gt_cand is not None

            # 2.2 预测文本 -> 候选池（候选匹配率）
            pred_cand, pred_score = match_to_candidates(
                pred_text,
                candidates,
                name_key=candidate_name_key,
                threshold=pred_match_threshold,
            )
            pred_in_pool = pred_cand is not None

            # 2.3 判断是否为同一物品（正确率）
            if has_gt_in_pool and pred_in_pool:
                # 若有稳定 ID 字段，使用 ID 对比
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

            # 2.4 兜底：不经过候选池，直接 label vs pred_text 的模糊正确
            direct_fuzzy_correct = (
                fuzzy_similarity(label, pred_text) >= same_item_threshold
            )
            # direct_fuzzy_correct 仅作为记录字段，整体指标在外部通过 all_records 统一计算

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

        # 每次生成后，把当前全量记录写回到 JSON 文件，保证格式合法且便于实时查看
        if save_results_path:
            with open(save_results_path, "w", encoding="utf-8") as f:
                json.dump(all_records, f, ensure_ascii=False, indent=2)

        if len(example_records) < show_examples:
            example_records.append(record)

        # 实时在终端中打印简要信息（截断避免过长）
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
    parser = argparse.ArgumentParser(description="评估 SFT 模型在测试集上的效果（正确率+生成详情）")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="../models/Qwen2.5-7B-Instruct",
        help="基础模型路径（未微调的 Qwen2.5-7B-Instruct）",
    )
    parser.add_argument(
        "--sft_model_path",
        type=str,
        default="../models/sft_qwen2.5_7b/final_checkpoint",
        help="SFT LoRA 模型路径（例如 sft.py 保存的 final_checkpoint 文件夹）",
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="./test_prompt_for_eval_chatml.json",
        help="测试集路径（JSON list），例如 Reasoning_Eval/test_prompt_for_eval_chatml.json",
    )
    parser.add_argument(
        "--prompt_field",
        type=str,
        default="prompt",
        help="测试集中作为模型输入的字段名，例如 'prompt' 或 'text'",
    )
    parser.add_argument(
        "--label_field",
        type=str,
        default="answer",
        help="测试集中的标签字段名（正确推荐项），例如 'answer'",
    )
    parser.add_argument(
        "--candidates_field",
        type=str,
        default="candidates",
        help="测试集中候选池字段名，例如 'candidates'",
    )
    parser.add_argument(
        "--candidate_name_key",
        type=str,
        default="item_name",
        help="候选字典中表示物品名称的 key，例如 'item_name'",
    )
    parser.add_argument(
        "--candidate_id_key",
        type=str,
        default="item_id",
        help="候选字典中表示物品 ID 的 key，例如 'item_id'",
    )
    parser.add_argument(
        "--gt_match_threshold",
        type=float,
        default=0.80,
        help="标注答案与候选名称的模糊匹配阈值，>= 此值认为标注可被候选覆盖（召回）",
    )
    parser.add_argument(
        "--pred_match_threshold",
        type=float,
        default=0.80,
        help="模型最终推荐与候选名称的模糊匹配阈值，>= 此值认为推荐命中候选池",
    )
    parser.add_argument(
        "--same_item_threshold",
        type=float,
        default=0.90,
        help="在候选维度判断“同一物品”的相似度阈值",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="用于评估的最大样本数（None 表示使用全部样本）",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="生成时的最大新 token 数（默认 1024，确保生成能走到 Final Recommendation 部分）",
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
        help="是否使用 4-bit 量化加载模型（需要 bitsandbytes）",
    )
    parser.add_argument(
        "--save_results_path",
        type=str,
        default="./results/eval_sft_results.json",
        help="评估结果保存路径（逐条样本 JSON 行，实时追加写入）",
    )
    parser.add_argument(
        "--save_metrics_path",
        type=str,
        default="./results/eval_sft_metrics.json",
        help="整体评估指标保存路径（单个 JSON 文件，在评估结束后写入）",
    )

    args = parser.parse_args()

    print(f"Loading test data from: {args.test_data_path}")
    test_data = load_test_data(args.test_data_path)
    print(f"Total test samples: {len(test_data)}")

    # 断点续跑：如果已有结果文件，先读取其中的记录，计算已经完成的样本数量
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
            print(f"Warning: Failed to load existing results from {args.save_results_path}, "
                  f"starting from scratch. Error: {e}")
            existing_records = []
            start_index_offset = 0

    # 根据已经完成的数量，截取剩余需要评估的样本
    if start_index_offset >= len(test_data):
        print("All samples already evaluated according to existing results file. Nothing to do.")
        all_records = existing_records
        metrics = compute_metrics_from_records(all_records)
        examples = existing_records[:min(len(existing_records), 20)]
    else:
        remaining_data = test_data[start_index_offset:]

        model, tokenizer, device = load_sft_model_and_tokenizer(
            base_model_path=args.base_model_path,
            sft_model_path=args.sft_model_path,
            use_4bit=args.use_4bit,
        )

        examples_new, all_records = evaluate_sft(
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

        # 基于全部记录重新统计指标
        metrics = compute_metrics_from_records(all_records)
        # examples 使用新一轮生成的 examples（含起始索引偏移），如果没有新样本则回退到历史记录
        examples = examples_new if examples_new else existing_records[:min(len(existing_records), 20)]

    print("\n=========== Evaluation Result ==========")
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
    print("========================================\n")

    # 将整体指标保存到单独的 JSON 文件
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
        print(f"Prediction (extracted, normalized): {ex['prediction_extracted_normalized']}")
        print(f"Label (normalized): {ex['label_normalized']}")
        print("Prediction (raw):")
        print(ex["prediction_raw"])
        print("-" * 40)


if __name__ == "__main__":
    main()


