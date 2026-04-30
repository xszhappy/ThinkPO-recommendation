#!/usr/bin/env python
"""Filter samples whose answer is not present in candidates.

This utility is intended for recommendation datasets stored as a JSON dict:

{
  "0": {
    "history": [...],
    "candidates": {"1": "...", "2": "..."},
    "answer": "...",
    ...
  }
}

By default, it detects invalid samples from the input file, removes them,
renumbers the output to consecutive ids, and writes a source-id map.

Examples:
  python filter_invalid_answer_candidates.py \
    --input Long_CoT_Generate/home_kitchen_outputs/train_long_cot_home_kitchen_gt.json \
    --output Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_gt_clean.json

  python filter_invalid_answer_candidates.py \
    --input Long_CoT_Generate/home_kitchen_outputs/train_long_cot_home_kitchen_rejected.json \
    --output Long_CoT_Generate/home_kitchen_train_ready/train_long_cot_home_kitchen_rejected_clean.json \
    --remove-ids 894
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def load_json_dict(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON dict at {path}, got {type(data).__name__}")
    return data


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sorted_keys(data: Dict[str, Any]) -> List[str]:
    def sort_key(value: str) -> Tuple[int, Any]:
        text = str(value)
        if text.isdigit():
            return (0, int(text))
        return (1, text)

    return sorted(data.keys(), key=sort_key)


def candidate_values(item: Dict[str, Any]) -> List[Any]:
    candidates = item.get("candidates") or item.get("candidate_items") or item.get("candidate") or {}
    if isinstance(candidates, dict):
        return list(candidates.values())
    if isinstance(candidates, list):
        return candidates
    return []


def answer_value(item: Dict[str, Any]) -> str:
    return str(item.get("answer") or item.get("target") or item.get("gt") or item.get("label") or "")


def detect_invalid_ids(data: Dict[str, Any]) -> Tuple[Set[str], List[str], List[str]]:
    invalid: Set[str] = set()
    missing_answer: List[str] = []
    missing_candidates: List[str] = []

    for key in sorted_keys(data):
        item = data[key]
        if not isinstance(item, dict):
            invalid.add(str(key))
            continue

        answer = normalize_text(answer_value(item))
        candidates = [normalize_text(v) for v in candidate_values(item)]

        if not answer:
            missing_answer.append(str(key))
            invalid.add(str(key))
            continue
        if not candidates:
            missing_candidates.append(str(key))
            invalid.add(str(key))
            continue
        if answer not in candidates:
            invalid.add(str(key))

    return invalid, missing_answer, missing_candidates


def parse_remove_ids(values: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.add(part)
    return out


def load_remove_ids_file(path: Path) -> Set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {str(x) for x in data}
    if isinstance(data, dict):
        for key in ("removed_source_ids", "invalid_ids", "answer_not_in_candidates_sample"):
            value = data.get(key)
            if isinstance(value, list):
                return {str(x) for x in value}
    raise ValueError(
        f"Cannot parse remove ids from {path}. Expected a list or a dict with "
        "removed_source_ids / invalid_ids / answer_not_in_candidates_sample."
    )


def filter_data(
    data: Dict[str, Any],
    remove_ids: Set[str],
    *,
    keep_original_ids: bool,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    cleaned: Dict[str, Any] = {}
    source_id_map: Dict[str, str] = {}
    next_id = 0

    for old_key in sorted_keys(data):
        old_key_str = str(old_key)
        if old_key_str in remove_ids:
            continue

        if keep_original_ids:
            new_key = old_key_str
        else:
            new_key = str(next_id)
            next_id += 1

        cleaned[new_key] = data[old_key]
        source_id_map[new_key] = old_key_str

    return cleaned, source_id_map


def build_default_path(output: Path, suffix: str) -> Path:
    return output.with_name(f"{output.stem}{suffix}{output.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove samples whose answer is absent from candidates and optionally renumber ids."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input JSON dict path.")
    parser.add_argument("--output", required=True, type=Path, help="Cleaned output JSON path.")
    parser.add_argument(
        "--remove-ids",
        nargs="*",
        default=[],
        help="Explicit source ids to remove. Accepts space-separated ids or comma-separated groups.",
    )
    parser.add_argument(
        "--remove-ids-file",
        type=Path,
        default=None,
        help="JSON list or report file containing ids to remove.",
    )
    parser.add_argument(
        "--keep-original-ids",
        action="store_true",
        help="Do not renumber output keys. Default renumbers to 0..N-1.",
    )
    parser.add_argument(
        "--map-output",
        type=Path,
        default=None,
        help="Where to save new-id to source-id mapping. Default: <output>_source_id_map.json.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Where to save filtering report. Default: <output>_filter_report.json.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print the report; do not write files.")
    args = parser.parse_args()

    data = load_json_dict(args.input)
    detected_invalid, missing_answer, missing_candidates = detect_invalid_ids(data)

    remove_ids = set(detected_invalid)
    explicit_ids = parse_remove_ids(args.remove_ids)
    remove_ids.update(explicit_ids)
    if args.remove_ids_file:
        remove_ids.update(load_remove_ids_file(args.remove_ids_file))

    cleaned, source_id_map = filter_data(
        data,
        remove_ids,
        keep_original_ids=args.keep_original_ids,
    )

    remaining_invalid, remaining_missing_answer, remaining_missing_candidates = detect_invalid_ids(cleaned)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "input_count": len(data),
        "output_count": len(cleaned),
        "detected_invalid_count": len(detected_invalid),
        "explicit_remove_count": len(explicit_ids),
        "total_removed_count": len(remove_ids),
        "removed_source_ids": sorted(remove_ids, key=lambda x: int(x) if str(x).isdigit() else str(x)),
        "missing_answer_ids": missing_answer,
        "missing_candidates_ids": missing_candidates,
        "keep_original_ids": bool(args.keep_original_ids),
        "remaining_invalid_count": len(remaining_invalid),
        "remaining_invalid_ids": sorted(remaining_invalid, key=lambda x: int(x) if str(x).isdigit() else str(x)),
        "remaining_missing_answer_ids": remaining_missing_answer,
        "remaining_missing_candidates_ids": remaining_missing_candidates,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    map_output = args.map_output or build_default_path(args.output, "_source_id_map")
    report_output = args.report_output or build_default_path(args.output, "_filter_report")
    save_json(args.output, cleaned)
    save_json(map_output, source_id_map)
    save_json(report_output, report)


if __name__ == "__main__":
    main()
