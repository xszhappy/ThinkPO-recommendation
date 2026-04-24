import argparse
import json
import os
import random
import sys
from copy import deepcopy
from typing import Any, Dict, List, Optional


# -----------------------------
# In-code dataset configuration
# -----------------------------
# `count` semantics:
#   -1 : use all samples
#   >0 : use first N samples
#    0 : use none
#
# `integrity` semantics:
#   auto          : use the role default validation policy
#   strict        : require complete / normal fields for that role
#   allow_missing : allow incomplete reasoning fields
#
# `force_missing_cot` semantics:
#   False : keep original reasoning
#   True  : forcibly drop all CoT reasoning fields and keep only recommendation / decision.
#           The source will also be treated as `allow_missing`.
LONG_COT_SOURCES = [
    {
        "path": "../Long_CoT_Generate/train_long_cot_gt.json",
        "count": -1,
        "integrity": "auto",
        "force_missing_cot": False,
    },
]

SHORT_COT_SOURCES = [
    {
        "path": "../Short_CoT_Generate/train_short_cot_gt.json",
        "count": -1,
        "integrity": "auto",
        "force_missing_cot": True,
    },
]

WRONG_LONG_SOURCES = [
    {
        "path": "../Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json",
        "count": 0,
        "integrity": "auto",
        "force_missing_cot": False,
    },
    # Supports incomplete data (e.g., still_rejected): only key/original_rec are required.
    {
        "path": "../Long_CoT_Generate/train_long_cot_gt_still_rejected.json",
        "count": 0,
        "integrity": "allow_missing",
        "force_missing_cot": False,
    },
]

# Global switch (code-only, by role):
# NOTE: mode should be adjusted in code only, not by CLI arguments.
# Typical setup:
#   long=False  -> keep chosen long CoT intact
#   short=True  -> force short-CoT source to decision-only
#   wrong=True  -> force wrong/rejected source to decision-only
FORCE_MISSING_COT_BY_ROLE: Dict[str, bool] = {
    "long": False,
    "short": True,
    "wrong": True,
}

def _create_key(data_point: Dict[str, Any]) -> str:
    """Must be identical to `Reasoning_DPO/dpo.py`'s create_key()."""
    history = data_point.get("history", [])
    if not isinstance(history, list):
        history = []
    candidates = data_point.get("candidates", {})
    if not isinstance(candidates, dict):
        candidates = {}
    history_str = "::".join(history)
    candidates_str = "::".join(sorted([f"{k}:{v}" for k, v in candidates.items()]))
    return f"{history_str}||{candidates_str}"


def _load_json_dict_as_list(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        data_dict = json.load(f)
    # dpo.py does the same: iterates `.items()` and appends values.
    return [v for _, v in data_dict.items()]


def _has_recommendation(item: Dict[str, Any]) -> bool:
    if item.get("original_recommendation") or item.get("recommendation_decision") or item.get("answer"):
        return True
    lc = item.get("long_cot_reasoning", {}) or {}
    sc = item.get("short_cot_reasoning", {}) or {}
    if isinstance(lc, dict) and bool(lc.get("4", "")):
        return True
    if isinstance(sc, dict) and bool(sc.get("3", "")):
        return True
    return False


def _apply_force_missing_cot(item: Dict[str, Any], role: str) -> Dict[str, Any]:
    new_item = deepcopy(item)
    if role in {"long", "wrong"}:
        # 强制 missing：完全去掉 CoT，仅保留 recommendation / decision 字段
        new_item.pop("long_cot_reasoning", None)
    elif role == "short":
        # short 路径在强制 missing 时，不使用原始 CoT；
        # 但为了与 dpo.py 的格式化流程兼容，注入一条模板化的自动补全推理。
        rec = new_item.get("recommendation_decision") or new_item.get("answer") or ""
        if rec:
            new_item["short_cot_reasoning"] = {
                "1": f"After reviewing the user's purchase history and candidate items, the final recommendation is {rec}."
            }
        else:
            new_item.pop("short_cot_reasoning", None)
    return new_item


def _is_valid_item(item: Dict[str, Any], role: str, integrity: str) -> bool:
    key_ok = _create_key(item) != "||"
    if integrity == "allow_missing":
        return True
    if integrity == "strict":
        if role == "long":
            return key_ok and isinstance(item.get("long_cot_reasoning", {}), dict) and _has_recommendation(item)
        if role == "short":
            return key_ok and isinstance(item.get("short_cot_reasoning", {}), dict) and _has_recommendation(item)
        if role == "wrong":
            return key_ok and _has_recommendation(item)
        return key_ok
    # integrity == "auto"
    if role in ("long", "short"):
        return key_ok
    # wrong: allow incomplete cot, but must be matchable and have recoverable recommendation.
    return key_ok and _has_recommendation(item)


def _load_multi_sources(
    sources: List[Dict[str, Any]],
    role: str,
    force_missing_cot_override: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    script_dir = os.path.dirname(__file__)
    for cfg in sources:
        raw_path = str(cfg["path"])
        p = raw_path if os.path.isabs(raw_path) else os.path.abspath(os.path.join(script_dir, raw_path))
        count = int(cfg.get("count", -1))
        integrity = str(cfg.get("integrity", "auto")).strip().lower()
        force_missing_cot = bool(cfg.get("force_missing_cot", False))
        if force_missing_cot_override is not None:
            force_missing_cot = force_missing_cot_override

        if force_missing_cot:
            integrity = "allow_missing"
        if integrity not in {"auto", "strict", "allow_missing"}:
            raise ValueError(f"Invalid integrity='{integrity}' in source: {cfg}")

        items = _load_json_dict_as_list(p)
        if count == 0:
            chosen = []
        elif count < 0:
            chosen = items
        else:
            chosen = items[:count]

        if force_missing_cot:
            chosen = [_apply_force_missing_cot(x, role=role) for x in chosen]

        filtered = [x for x in chosen if _is_valid_item(x, role=role, integrity=integrity)]
        merged.extend(filtered)
        print(
            f"[load] role={role} integrity={integrity} force_missing_cot={force_missing_cot} {p} count={count} "
            f"-> used={len(filtered)} / picked={len(chosen)} / total={len(items)}"
        )
    return merged

def _ensure_original_recommendation(item: Dict[str, Any]) -> None:
    """
    `Reasoning_DPO/dpo.py`'s wrong_long_cot branch expects:
      original_rec = matched_rejected.get("original_recommendation", "")
    """
    if item.get("original_recommendation"):
        return
    rec = item.get("recommendation_decision") or item.get("answer") or ""
    if not rec:
        lc = item.get("long_cot_reasoning", {}) or {}
        if isinstance(lc, dict):
            rec = lc.get("4", "") or lc.get("3", "") or ""
    if rec:
        item["original_recommendation"] = rec


def _dump_list_as_json_dict(items: List[Dict[str, Any]], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_dict = {str(i): item for i, item in enumerate(items)}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, ensure_ascii=False, indent=2)


def main():
    script_dir = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--use_cli_single_dataset", action="store_true", help="Use CLI single-dataset paths instead of in-code multi-source config.")
    ap.add_argument("--long_cot_dataset", type=str, default="../Long_CoT_Generate/train_long_cot_gt.json")
    ap.add_argument("--short_cot_dataset", type=str, default="../Short_CoT_Generate/train_short_cot_gt.json")
    ap.add_argument("--wrong_long_generated_dataset", type=str, default="../Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json")
    ap.add_argument(
        "--wrong_long_max_keys",
        type=int,
        default=700,
        help="Max number of (history+candidates) keys that will get wrong_long_cot inserted.",
    )
    ap.add_argument(
        "--wrong_long_keep_all_rejected_per_key",
        action="store_true",
        help="If multiple rejected samples exist for one key, keep all of them (dpo.py will still randomly pick one).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=1958,
    )

    # Pass-through to dpo.py (optional)
    ap.add_argument("--output_dir", type=str, default=None, help="Override dpo.py output_dir")
    ap.add_argument("--logging_dir", type=str, default=None, help="Override dpo.py logging_dir")
    ap.add_argument("--dry_run", action="store_true", help="Only prepare dataset files; do not start training.")

    args = ap.parse_args()
    rng = random.Random(args.seed)
    # Mode is controlled in code only.
    force_missing_long = bool(FORCE_MISSING_COT_BY_ROLE.get("long", False))
    force_missing_short = bool(FORCE_MISSING_COT_BY_ROLE.get("short", False))
    force_missing_wrong = bool(FORCE_MISSING_COT_BY_ROLE.get("wrong", False))

    if args.use_cli_single_dataset:
        long_path = args.long_cot_dataset if os.path.isabs(args.long_cot_dataset) else os.path.abspath(os.path.join(script_dir, args.long_cot_dataset))
        short_path = args.short_cot_dataset if os.path.isabs(args.short_cot_dataset) else os.path.abspath(os.path.join(script_dir, args.short_cot_dataset))
        wrong_path = args.wrong_long_generated_dataset if os.path.isabs(args.wrong_long_generated_dataset) else os.path.abspath(os.path.join(script_dir, args.wrong_long_generated_dataset))
        long_list = _load_json_dict_as_list(long_path)
        short_list = _load_json_dict_as_list(short_path)
        wrong_long_list = _load_json_dict_as_list(wrong_path)
        if force_missing_long:
            long_list = [_apply_force_missing_cot(x, role="long") for x in long_list]
        if force_missing_short:
            short_list = [_apply_force_missing_cot(x, role="short") for x in short_list]
        if force_missing_wrong:
            wrong_long_list = [_apply_force_missing_cot(x, role="wrong") for x in wrong_long_list]
        print(
            "[mode] use_cli_single_dataset=True "
            f"force_missing_by_role={{'long': {force_missing_long}, 'short': {force_missing_short}, 'wrong': {force_missing_wrong}}}"
        )
    else:
        long_list = _load_multi_sources(LONG_COT_SOURCES, role="long", force_missing_cot_override=force_missing_long)
        short_list = _load_multi_sources(SHORT_COT_SOURCES, role="short", force_missing_cot_override=force_missing_short)
        wrong_long_list = _load_multi_sources(WRONG_LONG_SOURCES, role="wrong", force_missing_cot_override=force_missing_wrong)
        print(
            "[mode] use in-code multi-source config "
            f"force_missing_by_role={{'long': {force_missing_long}, 'short': {force_missing_short}, 'wrong': {force_missing_wrong}}}"
        )

    # Defensive: ensure force-missing truly strips CoT fields before any downstream dumping/training.
    # (Some datasets may carry both long/short cot fields, or legacy keys; strip again unconditionally.)
    if force_missing_long:
        long_list = [_apply_force_missing_cot(x, role="long") for x in long_list]
    if force_missing_short:
        short_list = [_apply_force_missing_cot(x, role="short") for x in short_list]
    if force_missing_wrong:
        wrong_long_list = [_apply_force_missing_cot(x, role="wrong") for x in wrong_long_list]

    long_keys = set(_create_key(x) for x in long_list)
    short_keys = set(_create_key(x) for x in short_list)

    # Build rejected-by-key index.
    rejected_by_key: Dict[str, List[Dict[str, Any]]] = {}
    for item in wrong_long_list:
        item2 = deepcopy(item)
        _ensure_original_recommendation(item2)
        key = _create_key(item2)
        if key == "||":
            continue
        if key not in rejected_by_key:
            rejected_by_key[key] = []
        rejected_by_key[key].append(item2)

    eligible_keys = [k for k in rejected_by_key.keys() if k in long_keys and k in short_keys]
    if args.wrong_long_max_keys and args.wrong_long_max_keys > 0:
        rng.shuffle(eligible_keys)
        eligible_keys = eligible_keys[: args.wrong_long_max_keys]

    selected_rejected_items: List[Dict[str, Any]] = []
    for k in eligible_keys:
        items = rejected_by_key.get(k, [])
        if not items:
            continue
        if args.wrong_long_keep_all_rejected_per_key:
            selected_rejected_items.extend(items)
        else:
            selected_rejected_items.append(items[0])  # dpo.py will random.choice anyway

    # If forcing missing-CoT mode, strip any CoT/reasoning fields from rejected samples too.
    # (Otherwise the dumped rejected JSON may still carry full long_cot_reasoning from the source.)
    if force_missing_wrong:
        selected_rejected_items = [_apply_force_missing_cot(x, role="wrong") for x in selected_rejected_items]

    # Save temporary rejected dataset for dpo.py to consume.
    # Use a local relative-ish folder: ./_tmp_dpo_inputs/
    tmp_dir = os.path.join(os.path.dirname(__file__), "_tmp_dpo_inputs")
    out_rejected_path = os.path.join(
        tmp_dir, f"train_long_cot_gt_wrong_long_from_generated_wrong_long_max_keys_{args.wrong_long_max_keys or 'unlim'}.json"
    )
    _dump_list_as_json_dict(selected_rejected_items, out_rejected_path)

    out_long_path: Optional[str] = None
    out_short_path: Optional[str] = None
    # dpo.py only consumes file paths. If we modified data in-memory (multi-source merge, or force-missing),
    # dump processed long/short and reuse these paths for both dry-run inspection and real training.
    if (not args.use_cli_single_dataset) or force_missing_long or force_missing_short or force_missing_wrong:
        out_long_path = os.path.join(tmp_dir, "merged_long_cot_for_dpo.json")
        out_short_path = os.path.join(tmp_dir, "merged_short_cot_for_dpo.json")
        _dump_list_as_json_dict(long_list, out_long_path)
        _dump_list_as_json_dict(short_list, out_short_path)

    print(f"[prep] long_list={len(long_list)} short_list={len(short_list)} wrong_long_generated={len(wrong_long_list)}")
    print(f"[prep] eligible_keys={len(eligible_keys)} selected_rejected_items={len(selected_rejected_items)}")
    print(f"[prep] rejected_dataset_for_dpo={out_rejected_path}")
    if out_long_path and out_short_path:
        print(f"[prep] long_dataset_for_dpo={out_long_path}")
        print(f"[prep] short_dataset_for_dpo={out_short_path}")
    print(
        "[prep] force_missing_by_role="
        f"{{'long': {force_missing_long}, 'short': {force_missing_short}, 'wrong': {force_missing_wrong}}}"
    )
    print("[compat] original_recommendation fallback is adapter-side prefill; dpo.py itself only reads original_recommendation directly.")

    if len(short_list) == 0 and len(selected_rejected_items) == 0:
        raise RuntimeError(
            "No training pairs can be built: both short_list and selected_rejected_items are empty. "
            "Please check SHORT_COT_SOURCES/WRONG_LONG_SOURCES count settings."
        )

    if args.dry_run:
        return

    # Import dpo.py as a module; do NOT modify it.
    sys.path.append(os.path.dirname(__file__))
    import dpo as dpo_module  # type: ignore

    train_kwargs = dict(
        long_cot_dataset=args.long_cot_dataset if os.path.isabs(args.long_cot_dataset) else os.path.abspath(os.path.join(script_dir, args.long_cot_dataset)),
        short_cot_dataset=args.short_cot_dataset if os.path.isabs(args.short_cot_dataset) else os.path.abspath(os.path.join(script_dir, args.short_cot_dataset)),
        rejected_dataset=out_rejected_path,
    )

    if out_long_path and out_short_path:
        train_kwargs["long_cot_dataset"] = out_long_path
        train_kwargs["short_cot_dataset"] = out_short_path
    if args.output_dir:
        train_kwargs["output_dir"] = args.output_dir
    if args.logging_dir:
        train_kwargs["logging_dir"] = args.logging_dir

    # Call the original training function.
    dpo_module.train(**train_kwargs)


if __name__ == "__main__":
    main()


# python .\train_dpo_wrong_long_from_generated.py --wrong_long_max_keys 700
# python .\train_dpo_wrong_long_from_generated.py --force_missing_cot_all_sources --dry_run