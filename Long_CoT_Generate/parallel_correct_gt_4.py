from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def int_key(key: str) -> int:
    try:
        return int(key)
    except Exception:
        return 10**18


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: data[k] for k in sorted(data.keys(), key=int_key)}
    with path.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)


def read_count(path: Path) -> int:
    try:
        return len(load_json(path))
    except Exception:
        return -1


def split_existing_gt(base_gt: Dict[str, Any], part_paths: List[Path], ranges: List[tuple[int, int]]) -> None:
    for path, (start, end) in zip(part_paths, ranges):
        if path.exists():
            continue
        part = {
            k: v
            for k, v in base_gt.items()
            if start <= int_key(k) < end
        }
        save_json(path, part)


def merge_parts(base_gt: Dict[str, Any], part_paths: List[Path], output: Path) -> Dict[str, Any]:
    merged = dict(base_gt)
    for path in part_paths:
        part = load_json(path)
        merged.update(part)
    save_json(output, merged)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-way safe parallel GT correction and merge parts.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--max-correction-retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    output = Path(args.output).resolve()
    out_dir = output.parent
    prefix = output.with_suffix("")

    generated = load_json(Path(args.input).resolve())
    total = len(generated)
    chunk = (total + args.workers - 1) // args.workers
    ranges = [
        (i * chunk, min((i + 1) * chunk, total))
        for i in range(args.workers)
    ]

    base_gt = load_json(output)
    print(f"[Parallel] loaded base gt: {len(base_gt)}", flush=True)
    print(f"[Parallel] total={total}, workers={args.workers}, ranges={ranges}", flush=True)

    part_paths = [
        out_dir / f"{prefix.name}_part_{i:02d}.json"
        for i in range(args.workers)
    ]
    split_existing_gt(base_gt, part_paths, ranges)

    processes = []
    log_paths = []
    for i, ((start, end), part_path) in enumerate(zip(ranges, part_paths)):
        log_path = out_dir / f"{prefix.name}_part_{i:02d}.log"
        log_paths.append(log_path)
        cmd = [
            sys.executable,
            str(repo_root / "Long_CoT_Generate" / "3.correct_rejected_long_cot_gt.py"),
            "--input",
            str(Path(args.input).resolve()),
            "--rejected",
            str(Path(args.rejected).resolve()),
            "--output",
            str(part_path),
            "--start",
            str(start),
            "--end",
            str(end),
            "--delay",
            str(args.delay),
            "--max-correction-retries",
            str(args.max_correction_retries),
        ]
        log_file = log_path.open("a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((proc, log_file))
        print(f"[Parallel] worker {i} pid={proc.pid} range=[{start},{end}) part={part_path.name}", flush=True)

    while True:
        alive = 0
        counts = []
        for i, (proc, _) in enumerate(processes):
            if proc.poll() is None:
                alive += 1
            counts.append(read_count(part_paths[i]))
        print(f"[Progress] alive={alive}, part_counts={counts}, sum={sum(c for c in counts if c >= 0)}", flush=True)
        if alive == 0:
            break
        time.sleep(args.poll_seconds)

    exit_codes = []
    for proc, log_file in processes:
        exit_codes.append(proc.wait())
        log_file.close()

    print(f"[Parallel] worker exit codes: {exit_codes}", flush=True)
    if any(code != 0 for code in exit_codes):
        print("[Parallel] some workers failed; final merge is skipped.", flush=True)
        return 1

    merged = merge_parts(base_gt, part_paths, output)
    print(f"[Parallel] merged final gt count: {len(merged)}", flush=True)
    print(f"[Parallel] output: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
