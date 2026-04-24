"""
Short CoT 评估/匹配工具函数
"""

from __future__ import annotations

from typing import Dict, Optional


def _normalize_text(text: str) -> str:
    import html
    import codecs
    import re

    if text is None:
        return ""

    normalized = html.unescape(str(text))
    try:
        normalized = codecs.decode(normalized, "unicode_escape")
    except Exception:
        pass

    normalized = normalized.replace("\\\"", "\"").replace("\\'", "'").replace("\\\\", "\\")
    normalized = normalized.replace("\\", "")
    normalized = normalized.replace("\u00a0", " ")
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = " ".join(normalized.split())
    return normalized.strip().lower()


def check_decision_match(recommendation_decision: str, answer: str) -> bool:
    if not recommendation_decision or not answer:
        return False
    return _normalize_text(recommendation_decision) == _normalize_text(answer)


def find_best_match_in_candidates(recommendation: str, candidates: dict, answer: str) -> Optional[str]:
    """
    当抽取出来的推荐不完全等于 answer 时，尝试从 candidates 中找到最接近的 candidate。
    """
    if not recommendation or not candidates:
        return None

    rec_norm = _normalize_text(recommendation)
    answer_norm = _normalize_text(answer)

    # 1) answer 是否出现在推荐文本里：返回答案对应候选
    if answer_norm and answer_norm in rec_norm:
        for v in candidates.values():
            if _normalize_text(v) == answer_norm:
                return v

    # 2) 完全匹配
    for v in candidates.values():
        if rec_norm and rec_norm == _normalize_text(v):
            return v

    # 3) 模糊匹配（先包含关系，再 sequence matcher）
    from difflib import SequenceMatcher

    best = None
    best_sim = 0.0
    for v in candidates.values():
        v_norm = _normalize_text(v)
        if not v_norm:
            continue

        if v_norm in rec_norm or rec_norm in v_norm:
            sim = max(len(v_norm), len(rec_norm)) / max(len(rec_norm), len(v_norm))
        else:
            sim = SequenceMatcher(None, rec_norm, v_norm).ratio()

        if sim > best_sim:
            best_sim = sim
            best = v

    if best is None:
        # 兜底：如果 answer 归一化后等于某候选，返回它
        for v in candidates.values():
            if _normalize_text(v) == answer_norm:
                return v

    return best if best_sim >= 0.65 else None

