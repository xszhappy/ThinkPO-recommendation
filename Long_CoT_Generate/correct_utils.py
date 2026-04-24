"""
Long CoT：使用 answer 修正 rejected 样本的工具函数
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .prompt_builder import PromptBuilder
from .data_processor import DataProcessor

from .matching_utils import check_decision_match, find_best_match_in_candidates


class CorrectPromptBuilder(PromptBuilder):
    """修正用的Prompt构建器（在 prompt 中注入 ground truth）"""

    CORRECT_PROMPT_TEMPLATE = """You are a [dataset] recommendation system. Based on the user's behavior history, analyze in detail and recommend the most suitable item from the candidate items for the user. Suppose the correct answer is [ground truth].

User behavior history: [history].

Candidate items: [candidates].

Follow these steps for reasoning and recommendation.
1. User Profile Understanding: Analyze the user's historical behavior to identify key preferences
2. Item Feature Analysis: Examine the attributes of each candidate item.
3. Matching Logic Reasoning: Assess how well each item's features align with the user's preferences.
4. Recommendation Decision: Determine the final recommendation based on the above reasoning.

JSON OUTPUT FORMAT:
{
  "long_cot_reasoning": {
    "1": "User Profile Understanding: [your analysis]",
    "2": "Item Feature Analysis: [your analysis]",
    "3": "Matching Logic Reasoning: [your analysis]",
    "4": "Recommendation Decision: [your decision - MUST include the complete item name from candidates]"
  }
}

REQUIREMENTS:
- Output valid JSON only
- "long_cot_reasoning" must be a JSON object with keys "1", "2", "3", "4"
- Step 4 MUST contain the COMPLETE and EXACT item name from the candidates list (character-by-character match)
- The recommendation should match the correct answer: [ground truth]"""

    def __init__(self, dataset: str = "recommendation"):
        super().__init__(template=self.CORRECT_PROMPT_TEMPLATE, dataset=dataset)
        self.ground_truth: Optional[str] = None

    def build(self, history, candidates, dataset: str = None) -> str:
        prompt = super().build(history, candidates, dataset)
        if self.ground_truth:
            prompt = prompt.replace("[ground truth]", self.ground_truth)
        return prompt

    def set_ground_truth(self, ground_truth: Optional[str]):
        self.ground_truth = ground_truth


def _normalize_long_reasoning(ai_result: Dict[str, Any], processor: DataProcessor) -> Dict[str, str]:
    reasoning_data = ai_result.get("long_cot_reasoning", "")
    if isinstance(reasoning_data, dict):
        return reasoning_data
    if isinstance(reasoning_data, str):
        return processor._split_reasoning_into_steps(reasoning_data)
    return {}


def correct_one_rejected_item(
    *,
    item: Dict[str, Any],
    processor: DataProcessor,
    prompt_builder: CorrectPromptBuilder,
    candidates: Dict[str, str],
    answer: str,
    idx: Optional[int],
    max_correction_retries: int,
    max_api_retries: int,
    delay: Optional[float],
    verbose: bool,
) -> Tuple[Dict[str, Any], bool, int]:
    """
    对单条 rejected item 进行 answer 注入后重生成。

    Returns:
      - (result_item, success, attempts_used)
        success=False 时 result_item 中通常包含 original/final 等用于排查的信息。
    """
    original_recommendation = item.get("recommendation_decision", "")
    delay_val = delay  # 允许为 None，交给 DataProcessor 内部使用 Config.API_DELAY

    for attempt in range(1, max_correction_retries + 1):
        if verbose and attempt > 1 and idx is not None:
            # 给调用方输出更多信息（避免这里直接依赖 tqdm）
            pass

        prompt_builder.set_ground_truth(answer)
        try:
            ai_result = processor.process_single_item(
                item,
                max_retries=max_api_retries,
                delay=delay_val,
                idx=idx,
                verbose=verbose and attempt == 1,
            )
        finally:
            prompt_builder.set_ground_truth(None)

        if not ai_result:
            continue

        reasoning_dict = _normalize_long_reasoning(ai_result, processor)
        ai_decision = ai_result.get("recommendation_decision", "")

        final_decision = ai_decision
        if not check_decision_match(ai_decision, answer):
            best_match = find_best_match_in_candidates(ai_decision, candidates, answer)
            if best_match and check_decision_match(best_match, answer):
                final_decision = best_match

        result_item = {
            "history": item.get("history", []),
            "candidates": candidates,
            "answer": answer,
            "long_cot_reasoning": reasoning_dict,
            "recommendation_decision": final_decision,
        }

        if check_decision_match(final_decision, answer):
            return result_item, True, attempt

        # 仍不匹配：继续重试

    # 最终失败：返回排查用结构（最终 merged 数据会丢弃它）
    failed_item = {
        "history": item.get("history", []),
        "candidates": candidates,
        "answer": answer,
        "original_recommendation": original_recommendation,
        "final_recommendation": "",
        "status": "still_unmatched_after_correction",
        "attempts": max_correction_retries,
    }
    return failed_item, False, max_correction_retries

