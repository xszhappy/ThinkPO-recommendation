"""
Merge two hard-negative datasets into one rejected pool for DPO.

Goal:
- You already generated two kinds of hard negatives:
  1) WRCD: wrong reasoning + correct decision
  2) CRWD: correct reasoning + wrong decision
- WRCD often has fewer records (because of grouping constraints), while CRWD has larger coverage.
- We want a single "more complete" rejected dataset:
  - Use WRCD when available (WRCD overrides CRWD)
  - Otherwise fall back to CRWD

Merge key:
- Use the same (history + candidates) key as DPO training uses:
  key = "::".join(history) + "||" + "::".join(sorted(f"{k}:{v}" for k,v in candidates.items()))

Output:
- JSON dict: {"0": record, "1": record, ...}
- Each record keeps at least: history, candidates, long_cot_reasoning
- Also ensures `original_recommendation` exists (so DPO wrong branch can read it)
- Never writes `status` field
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

DEFAULT_WRCD = os.path.join(
    REPO_ROOT,
    "Long_CoT_Generate",
    "train_long_cot_gt_wrong_reasoning_correct_decision.json",
)
DEFAULT_CRWD = os.path.join(
    REPO_ROOT,
    "Long_CoT_Generate",
    "train_long_cot_gt_correct_reasoning_wrong_decision.json",
)
DEFAULT_OUT = os.path.join(
    REPO_ROOT,
    "Long_CoT_Generate",
    "train_long_cot_gt_merged_hard_negatives_wrcd_over_crwd.json",
)


def _create_key(dp: Dict[str, Any]) -> str:
    history = dp.get("history", [])
    if not isinstance(history, list):
        history = []
    candidates = dp.get("candidates", {})
    if not isinstance(candidates, dict):
        candidates = {}
    history_str = "::".join([str(x) for x in history])
    candidates_str = "::".join(sorted([f"{k}:{v}" for k, v in candidates.items()]))
    return f"{history_str}||{candidates_str}"


def _load_json_dict_as_list(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        return [v for _, v in obj.items()]
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    raise ValueError(f"Unsupported JSON top-level type at {path}: {type(obj)}")


def _ensure_original_recommendation(item: Dict[str, Any]) -> None:
    if item.get("original_recommendation"):
        return
    rec = item.get("recommendation_decision") or item.get("answer") or ""
    if not rec:
        lc = item.get("long_cot_reasoning", {}) or {}
        if isinstance(lc, dict):
            rec = lc.get("4", "") or lc.get("3", "") or ""
    rec = str(rec).strip()
    if rec:
        item["original_recommendation"] = rec


def _index_first_by_key(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Keep first record per key.
    (DPO later random-choices if multiple exist; here we prioritize coverage.)
    """
    out: Dict[str, Dict[str, Any]] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        if "status" in it:
            # skip still_rejected-like items
            continue
        k = _create_key(it)
        if k == "||":
            continue
        if k not in out:
            out[k] = it
    return out


def _as_json_dict(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {str(i): item for i, item in enumerate(items)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge WRCD and CRWD hard negatives (WRCD overrides CRWD).")
    ap.add_argument("--wrcd", type=str, default=DEFAULT_WRCD, help="WRCD JSON path (wrong reasoning, correct decision).")
    ap.add_argument("--crwd", type=str, default=DEFAULT_CRWD, help="CRWD JSON path (correct reasoning, wrong decision).")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT, help="Output merged JSON dict path.")
    ap.add_argument(
        "--keep_all_wrcd_per_key",
        action="store_true",
        help="If set, keep ALL WRCD records per key (then fill missing keys from CRWD).",
    )
    ap.add_argument(
        "--keep_all_crwd_per_key",
        action="store_true",
        help="If set, keep ALL CRWD records for keys not covered by WRCD.",
    )
    args = ap.parse_args()

    wrcd_list = _load_json_dict_as_list(args.wrcd)
    crwd_list = _load_json_dict_as_list(args.crwd)
    print(f"[load] wrcd={len(wrcd_list)} crwd={len(crwd_list)}")

    # Build indices.
    if args.keep_all_wrcd_per_key:
        wrcd_by_key: Dict[str, List[Dict[str, Any]]] = {}
        for it in wrcd_list:
            if not isinstance(it, dict) or "status" in it:
                continue
            k = _create_key(it)
            if k == "||":
                continue
            wrcd_by_key.setdefault(k, []).append(it)
    else:
        wrcd_first = _index_first_by_key(wrcd_list)
        wrcd_by_key = {k: [v] for k, v in wrcd_first.items()}

    if args.keep_all_crwd_per_key:
        crwd_by_key: Dict[str, List[Dict[str, Any]]] = {}
        for it in crwd_list:
            if not isinstance(it, dict) or "status" in it:
                continue
            k = _create_key(it)
            if k == "||":
                continue
            crwd_by_key.setdefault(k, []).append(it)
    else:
        crwd_first = _index_first_by_key(crwd_list)
        crwd_by_key = {k: [v] for k, v in crwd_first.items()}

    # Merge keys: WRCD overrides CRWD.
    merged: List[Dict[str, Any]] = []
    all_keys = sorted(set(list(crwd_by_key.keys()) + list(wrcd_by_key.keys())))
    for k in all_keys:
        chosen_group = wrcd_by_key.get(k) or crwd_by_key.get(k) or []
        for it in chosen_group:
            item = deepcopy(it)
            item.pop("status", None)
            _ensure_original_recommendation(item)
            merged.append(item)

    print(f"[merge] unique_keys={len(all_keys)} merged_records={len(merged)}")
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_as_json_dict(merged), f, ensure_ascii=False, indent=2)
    print(f"[save] {out_path}")


if __name__ == "__main__":
    main()

