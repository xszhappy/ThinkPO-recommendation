"""
Long CoT 评估/匹配工具函数
"""

from __future__ import annotations

from typing import Dict, Optional


def check_decision_match(recommendation_decision: str, answer: str) -> bool:
    """
    检查 recommendation_decision 是否与 answer 匹配。
    Long 侧采用较宽松的大小写不敏感匹配（保留原始文本边界）。
    """
    if not recommendation_decision or not answer:
        return False
    decision_clean = recommendation_decision.strip()
    answer_clean = answer.strip()
    return decision_clean == answer_clean or decision_clean.lower() == answer_clean.lower()


def find_best_match_in_candidates(
    recommendation: str,
    candidates: Dict[str, str],
    answer: str,
) -> Optional[str]:
    """
    当抽取出来的推荐不完全等于 answer 时，尝试从 candidates 中找到最接近的 candidate。

    优先返回 answer 对应的候选；其次尝试精确匹配；最后用包含/相似度做兜底。
    """
    if not recommendation or not candidates:
        return None

    recommendation_lower = recommendation.lower().strip()
    answer_lower = (answer or "").lower().strip()

    # 1) 若 answer 出现在推荐文本中，返回 candidates 中与 answer 精确匹配的值
    if answer_lower and answer_lower in recommendation_lower:
        for candidate_value in candidates.values():
            if candidate_value.lower().strip() == answer_lower:
                return candidate_value

    # 2) 推荐文本是否与某个 candidate 值完全一致
    for candidate_value in candidates.values():
        if recommendation_lower == candidate_value.lower().strip():
            return candidate_value

    # 3) 包含关系下找相似度更高的 candidate（宽松兜底）
    best_match = None
    best_similarity = 0.0

    for candidate_value in candidates.values():
        candidate_lower = candidate_value.lower().strip()

        if not candidate_lower:
            continue

        if candidate_lower in recommendation_lower:
            similarity = len(candidate_lower) / len(recommendation_lower) if recommendation_lower else 0.0
            if similarity >= 0.8 and similarity > best_similarity:
                best_similarity = similarity
                best_match = candidate_value
        elif recommendation_lower in candidate_lower:
            similarity = len(recommendation_lower) / len(candidate_lower) if candidate_lower else 0.0
            if similarity >= 0.8 and similarity > best_similarity:
                best_similarity = similarity
                best_match = candidate_value

    # 4) 如果仍找不到，且 answer 在 candidates 中，则直接返回 answer 对应的 candidate
    if best_match is None and answer_lower:
        for candidate_value in candidates.values():
            if candidate_value.lower().strip() == answer_lower:
                return candidate_value

    return best_match

