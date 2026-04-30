from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from eval_base import compute_metrics_from_records  # noqa: E402
from eval_ds import load_eval_data, safe_name  # noqa: E402


def load_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            return [x for x in data["results"] if isinstance(x, dict)]
    except Exception:
        return []
    return []


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def split_ranges(total: int, workers: int) -> List[tuple[int, int]]:
    chunk = (total + workers - 1) // workers
    return [
        (i * chunk, min((i + 1) * chunk, total))
        for i in range(workers)
        if i * chunk < total
    ]


def count_part(part_path: Path) -> int:
    records = load_records(part_path)
    if records:
        return len(records)
    shard_path = part_path.with_name(f"{part_path.stem}_shard_00{part_path.suffix}")
    return len(load_records(shard_path))


def merge_parts(part_paths: List[Path], output_path: Path) -> List[Dict[str, Any]]:
    by_index: Dict[int, Dict[str, Any]] = {}
    for part_path in part_paths:
        records = load_records(part_path)
        if not records:
            shard_path = part_path.with_name(f"{part_path.stem}_shard_00{part_path.suffix}")
            records = load_records(shard_path)
        for record in records:
            try:
                idx = int(record.get("index", -1))
            except Exception:
                continue
            if idx >= 0:
                by_index[idx] = record
    merged = [by_index[i] for i in sorted(by_index)]
    save_json(output_path, merged)
    return merged


def run_one_dataset(args: argparse.Namespace, test_data_path: Path, dataset_name: str) -> int:
    repo_root = CURRENT_DIR.parent
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(load_eval_data(str(test_data_path)))
    ranges = split_ranges(total, args.workers)
    final_results = output_dir / f"eval_ds_{safe_name(dataset_name)}_results.json"
    final_metrics = output_dir / f"eval_ds_{safe_name(dataset_name)}_metrics.json"
    part_paths = [
        output_dir / f"eval_ds_{safe_name(dataset_name)}_part_{i:02d}.json"
        for i in range(len(ranges))
    ]

    print(f"\n===== Parallel DeepSeek eval: {dataset_name} =====", flush=True)
    print(f"data={test_data_path}", flush=True)
    print(f"total={total}, workers={len(ranges)}, ranges={ranges}", flush=True)
    print(f"final_results={final_results}", flush=True)

    processes = []
    log_files = []
    for worker_id, ((start, end), part_path) in enumerate(zip(ranges, part_paths)):
        log_path = output_dir / f"eval_ds_{safe_name(dataset_name)}_part_{worker_id:02d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(CURRENT_DIR / "eval_ds.py"),
            "--test_data_path",
            str(test_data_path),
            "--dataset_names",
            f"{dataset_name}_part_{worker_id:02d}",
            "--start",
            str(start),
            "--end",
            str(end),
            "--model",
            args.model,
            "--output_dir",
            str(output_dir),
            "--save_results_path",
            str(part_path),
            "--save_metrics_path",
            str(output_dir / f"eval_ds_{safe_name(dataset_name)}_part_{worker_id:02d}_metrics.json"),
            "--concurrency",
            "1",
            "--resume",
            "--save_interval",
            str(args.save_interval),
            "--timeout",
            str(args.timeout),
            "--show_examples",
            "0",
            "--sample_retry_sleep",
            str(args.sample_retry_sleep),
            "--sample_retry_sleep_max",
            str(args.sample_retry_sleep_max),
        ]
        if args.strip_chatml:
            cmd.append("--strip_chatml")
        log_file = log_path.open("a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((proc, log_file))
        log_files.append(log_path)
        print(f"[worker {worker_id}] pid={proc.pid} range=[{start},{end}) part={part_path.name}", flush=True)

    while True:
        alive = 0
        counts = []
        for i, (proc, _) in enumerate(processes):
            if proc.poll() is None:
                alive += 1
            counts.append(count_part(part_paths[i]))
        print(f"[Progress:{dataset_name}] alive={alive}, part_counts={counts}, sum={sum(counts)}/{total}", flush=True)
        if alive == 0:
            break
        time.sleep(args.poll_seconds)

    exit_codes = []
    for proc, log_file in processes:
        exit_codes.append(proc.wait())
        log_file.close()

    print(f"[Parallel:{dataset_name}] worker exit codes: {exit_codes}", flush=True)
    if any(code != 0 for code in exit_codes):
        print(f"[Parallel:{dataset_name}] worker failed; merge skipped. Logs:", flush=True)
        for path in log_files:
            print(f"  {path}", flush=True)
        return 1

    merged = merge_parts(part_paths, final_results)
    if len(merged) != total:
        print(f"[Parallel:{dataset_name}] merged count mismatch: {len(merged)}/{total}", flush=True)
        return 2

    metrics = compute_metrics_from_records(merged)
    metrics.update(
        {
            "dataset_name": dataset_name,
            "test_data_path": str(test_data_path),
            "model": args.model,
            "results_path": str(final_results),
        }
    )
    save_json(final_metrics, metrics)
    print(f"[Parallel:{dataset_name}] merged={len(merged)}", flush=True)
    print(f"[Parallel:{dataset_name}] accuracy_candidates={metrics['accuracy_candidates'] * 100:.2f}%", flush=True)
    print(f"[Parallel:{dataset_name}] candidate_match_rate={metrics['candidate_match_rate'] * 100:.2f}%", flush=True)
    print(f"[Parallel:{dataset_name}] metrics={final_metrics}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Process-based 4-way DeepSeek eval, mirroring Long_CoT parallel runners.")
    parser.add_argument("--test_data_paths", nargs="+", required=True)
    parser.add_argument("--dataset_names", nargs="+", required=True)
    parser.add_argument("--output_dir", default="./Reasoning_Eval/results/deepseek_chat")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll_seconds", type=int, default=20)
    parser.add_argument("--save_interval", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--sample_retry_sleep", type=float, default=10.0)
    parser.add_argument("--sample_retry_sleep_max", type=float, default=120.0)
    parser.add_argument("--strip_chatml", action="store_true")
    args = parser.parse_args()

    if len(args.test_data_paths) != len(args.dataset_names):
        raise ValueError("--test_data_paths and --dataset_names must have the same length.")

    overall = 0
    for path, name in zip(args.test_data_paths, args.dataset_names):
        code = run_one_dataset(args, Path(path).resolve(), name)
        if code != 0:
            overall = code
            break
    return overall


if __name__ == "__main__":
    raise SystemExit(main())
