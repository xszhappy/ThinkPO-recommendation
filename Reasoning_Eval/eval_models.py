import os
import json
import argparse
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm


def load_test_data(path: str) -> List[Dict]:
    """加载 test_prompt.json，返回样本列表。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for uid, item in data.items():
        samples.append(
            {
                "uid": uid,
                "history": item["history"],
                "candidates": item["candidates"],
                "answer": item["answer"],
            }
        )
    return samples


def build_instruction(history: str, candidates: str) -> str:
    """
    根据 test_prompt.json 的字段构建指令。
    注意：这里的 history / candidates 已经是带序号的长字符串。
    """
    instruction = "Based on the user's purchase history, recommend the most suitable item from the candidates.\n\n"
    instruction += "User's Purchase History:\n"
    instruction += f"{history}\n\n"
    instruction += "Candidate Items:\n"
    instruction += f"{candidates}\n\n"
    instruction += "Please output the final recommended item name only, exactly as one of the candidate items."
    return instruction


def format_chatml_prompt(instruction: str) -> str:
    """封装成 Qwen2.5 的 ChatML 格式 prompt。"""
    return f"<|im_start|>user\n{instruction}\n<|im_end|>\n<|im_start|>assistant\n"


def load_model_and_tokenizer(model_path: str, device_map="auto"):
    """加载模型和 tokenizer，使用 4bit 量化（与训练配置一致）。"""
    print(f"\n[Load] Loading model from: {model_path}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device_map,
        quantization_config=bnb_config,
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    return model, tokenizer


@torch.no_grad()
def evaluate_model(
    model,
    tokenizer,
    test_samples: List[Dict],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> Dict:
    """在测试集上评估一个模型，返回简单准确率指标。"""
    correct = 0
    total = len(test_samples)

    for sample in tqdm(test_samples, desc="Evaluating"):
        instruction = build_instruction(sample["history"], sample["candidates"])
        prompt = format_chatml_prompt(instruction)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,  # 与 SFT cutoff_len 对齐
        )

        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        # 只取助手回复部分
        generated = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        pred_text = generated.strip()

        gold = sample["answer"].strip()

        # 取预测第一行，去掉多余引号
        first_line = pred_text.split("\n")[0].strip().strip('"').strip("'")

        # 简单匹配规则
        is_correct = (
            first_line == gold
            or gold in pred_text
            or first_line in gold
        )

        if is_correct:
            correct += 1

    acc = correct / total if total > 0 else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": acc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_path",
        type=str,
        default="../test_prompt.json",
        help="测试集 JSON 路径（默认 ../test_prompt.json）",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="../models/Qwen2.5-7B-Instruct",
        help="原始基础模型路径",
    )
    parser.add_argument(
        "--sft_model",
        type=str,
        default="../models/sft_qwen2.5_7b/final_checkpoint",
        help="SFT 后模型路径",
    )
    parser.add_argument(
        "--dpo_model",
        type=str,
        default="../models/dpo_qwen2.5_7b/final_checkpoint",
        help="DPO 后模型路径",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="最多评估多少条（-1 表示全部）",
    )
    args = parser.parse_args()

    # 1. 加载测试集
    samples = load_test_data(args.test_path)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    print(f"Loaded {len(samples)} test samples from {args.test_path}")

    results = {}

    # 2. 评估原始模型
    base_model, base_tok = load_model_and_tokenizer(args.base_model)
    print("\n[Eval] Base model")
    results["base"] = evaluate_model(base_model, base_tok, samples)

    # 3. 评估 SFT 后模型
    sft_model, sft_tok = load_model_and_tokenizer(args.sft_model)
    print("\n[Eval] SFT model")
    results["sft"] = evaluate_model(sft_model, sft_tok, samples)

    # 4. 评估 DPO 后模型
    dpo_model, dpo_tok = load_model_and_tokenizer(args.dpo_model)
    print("\n[Eval] DPO model")
    results["dpo"] = evaluate_model(dpo_model, dpo_tok, samples)

    # 5. 打印对比结果
    print("\n=== Evaluation Results ===")
    for name, res in results.items():
        print(
            f"{name.upper():4s} | total={res['total']:5d} | "
            f"correct={res['correct']:5d} | acc={res['accuracy']*100:6.2f}%"
        )


if __name__ == "__main__":
    main()


