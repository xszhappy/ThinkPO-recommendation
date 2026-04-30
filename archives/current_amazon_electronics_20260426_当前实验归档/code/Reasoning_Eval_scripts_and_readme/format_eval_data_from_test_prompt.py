import json
import argparse
from typing import Dict, Any, List


def sort_key_for_str_int(k: str):
    """帮助函数：优先按整数排序，否则放在最后。"""
    try:
        return int(k)
    except (ValueError, TypeError):
        return 10**9


def build_chatml_prompt(history: List[str], candidates: Dict[str, str]) -> str:
    """
    仿照 SFT 训练时的提问方式，把 history / candidates 拼成 ChatML prompt。
    结构示例见 models/sft_qwen2.5_7b/formatted_data/train_formatted.json。
    """
    # 用户输入
    lines: List[str] = []
    lines.append("Based on the user's purchase history, recommend the most suitable item from the candidates.")
    lines.append("")

    # 用户历史
    lines.append("User's Purchase History:")
    for idx, item in enumerate(history, start=1):
        lines.append(f"{idx}. {item}")
    lines.append("")

    # 候选列表（按 key 排序以保证稳定）
    lines.append("Candidate Items:")
    for k in sorted(candidates.keys(), key=sort_key_for_str_int):
        lines.append(f"{k}. {candidates[k]}")
    lines.append("")

    # 结尾提示
    lines.append("Please provide a detailed reasoning process and recommend the most suitable item.")

    user_block = "\n".join(lines)

    # 仿照训练数据中的 ChatML 包裹
    prompt = (
        "<|im_start|>user\n"
        + user_block
        + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt


def convert_test_prompt(
    input_path: str,
    output_path: str,
) -> None:
    """
    将 test_prompt_formatted.json 转换为评估用格式：
    - 按训练时的提问方式构造 ChatML prompt
    - 输出为 list[dict]，每个样本包含：
        - prompt: ChatML 格式的问题
        - answer: 正确候选名称
        - candidates: 原始 candidates dict（id -> 名称）
    """
    print(f"[读取] 从 {input_path} 加载测试数据...")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # data 可能是 dict{"0": {...}, ...} 或 list
    if isinstance(data, dict):
        # 尝试按数字键排序
        keys = sorted(data.keys(), key=sort_key_for_str_int)
        samples_in = [data[k] for k in keys]
    elif isinstance(data, list):
        samples_in = data
    else:
        raise ValueError(f"不支持的测试数据顶层类型: {type(data)}")

    converted: List[Dict[str, Any]] = []
    for idx, item in enumerate(samples_in):
        history = item.get("history", [])
        candidates = item.get("candidates", {})
        answer = item.get("answer", "")

        if not isinstance(history, list):
            raise ValueError(f"样本 {idx} 的 history 不是列表类型: {type(history)}")
        if not isinstance(candidates, dict):
            raise ValueError(f"样本 {idx} 的 candidates 不是字典类型: {type(candidates)}")

        prompt = build_chatml_prompt(history, candidates)

        converted.append(
            {
                "prompt": prompt,
                "answer": answer,
                "candidates": candidates,
            }
        )

    print(f"[转换] 共转换 {len(converted)} 条样本。")
    print(f"[保存] 写入到 {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print("[完成] 可以使用 eval_sft.py 对该文件进行评估，例如：")
    print(
        f"  python eval_sft.py "
        f"--test_data_path {output_path} "
        f"--prompt_field prompt --label_field answer "
        f"--candidates_field candidates"
    )


def main():
    parser = argparse.ArgumentParser(
        description="将 test_prompt_formatted.json 转换为仿照训练提问方式的评估输入文件"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="../test_prompt_formatted.json",
        help="输入测试文件路径（默认: ../test_prompt_formatted.json）",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="./test_prompt_for_eval_chatml.json",
        help="输出评估文件路径（默认: ./test_prompt_for_eval_chatml.json，保存在 Reasoning_Eval 目录）",
    )

    args = parser.parse_args()
    convert_test_prompt(args.input, args.output)


if __name__ == "__main__":
    main()


