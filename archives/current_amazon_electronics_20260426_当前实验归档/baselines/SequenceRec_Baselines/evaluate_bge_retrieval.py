import argparse
import html
import json
import os
import re
from typing import Dict, List

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from data_utils import load_test_prompt_formatted


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
EMBEDDINGS_DIR = os.path.join(REPO_ROOT, "models", "embeddings")


def resolve_default_embedding_dir() -> str:
    candidates = [
        os.path.join(EMBEDDINGS_DIR, "bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "bge-base-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-base-en-v1.5"),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
            return candidate
    return "BAAI/bge-large-en-v1.5"


DEFAULT_EMBEDDING_DIR = resolve_default_embedding_dir()


def _norm_text(s: str) -> str:
    s = html.unescape(str(s) if s is not None else "")
    return re.sub(r"\s+", " ", s).strip().lower()


def _build_history_text(history: List[str], max_history_items: int) -> str:
    hist = history[-max_history_items:] if max_history_items > 0 else history
    return "User interaction history: " + " ; ".join(hist)


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts(
    *,
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
    pooling: str,
    prefix: str = "",
) -> torch.Tensor:
    model.eval()
    outputs: List[torch.Tensor] = []
    total = (len(texts) + batch_size - 1) // batch_size if texts else 0
    for start in tqdm(range(0, len(texts), batch_size), total=total, desc="Embedding"):
        chunk = [prefix + text for text in texts[start : start + batch_size]]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        if pooling == "cls":
            emb = out.last_hidden_state[:, 0, :]
        elif pooling == "mean":
            emb = _mean_pool(out.last_hidden_state, enc["attention_mask"])
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        outputs.append(F.normalize(emb, p=2, dim=-1).cpu())
    if not outputs:
        return torch.empty(0)
    return torch.cat(outputs, dim=0)


def _unique_texts(rows: List[Dict], history_mode: str, max_history_items: int) -> List[str]:
    texts = set()
    for row in rows:
        texts.update(row["candidates"].values())
        if history_mode == "concat":
            texts.add(_build_history_text(row["history"], max_history_items))
        else:
            hist = row["history"][-max_history_items:] if max_history_items > 0 else row["history"]
            texts.update(hist)
    return sorted(text for text in texts if text)


def _history_embedding(
    *,
    row: Dict,
    text_to_idx: Dict[str, int],
    embeddings: torch.Tensor,
    history_mode: str,
    max_history_items: int,
) -> torch.Tensor:
    if history_mode == "concat":
        text = _build_history_text(row["history"], max_history_items)
        return embeddings[text_to_idx[text]]

    hist = row["history"][-max_history_items:] if max_history_items > 0 else row["history"]
    hist = [text for text in hist if text in text_to_idx]
    if not hist:
        return torch.zeros(embeddings.size(1))

    if history_mode == "last":
        return embeddings[text_to_idx[hist[-1]]]

    if history_mode == "mean":
        vec = embeddings[[text_to_idx[text] for text in hist]].mean(dim=0)
        return F.normalize(vec, p=2, dim=-1)

    raise ValueError(f"Unsupported history_mode: {history_mode}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate a BGE embedding retrieval baseline on candidate recommendation.")
    ap.add_argument("--test_json", type=str, default="../test_prompt_formatted.json")
    ap.add_argument("--embedding_model", type=str, default=DEFAULT_EMBEDDING_DIR)
    ap.add_argument("--save_path", type=str, default="../Reasoning_Eval/results/eval_bge_large_retrieval.json")
    ap.add_argument("--history_mode", choices=["concat", "mean", "last"], default="concat")
    ap.add_argument("--max_history_items", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    ap.add_argument(
        "--query_prefix",
        type=str,
        default="Represent this sentence for searching relevant passages: ",
        help="BGE-style prefix applied only to user history queries.",
    )
    ap.add_argument("--local_files_only", action="store_true", default=True)
    args = ap.parse_args()

    rows = load_test_prompt_formatted(args.test_json)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = args.embedding_model
    local_only = args.local_files_only or os.path.isdir(model_path)
    print(f"[embed_model] {model_path}")
    print(f"[device] {device}")
    print(f"[history_mode] {args.history_mode}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
    model = AutoModel.from_pretrained(model_path, local_files_only=local_only).to(device)

    # Encode candidate/item texts without query prefix. In concat mode, user histories
    # are encoded separately with a BGE query prefix, so only candidates are needed here.
    if args.history_mode == "concat" and args.query_prefix:
        all_texts = sorted({text for row in rows for text in row["candidates"].values() if text})
    else:
        all_texts = _unique_texts(rows, args.history_mode, args.max_history_items)
    item_embeddings = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=all_texts,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=args.pooling,
        prefix="",
    )
    text_to_idx = {text: i for i, text in enumerate(all_texts)}

    # For concatenated histories, encode the user-side query separately with the BGE query prefix.
    query_embeddings = None
    query_to_idx: Dict[str, int] = {}
    if args.history_mode == "concat" and args.query_prefix:
        query_texts = sorted({_build_history_text(row["history"], args.max_history_items) for row in rows})
        query_embeddings = embed_texts(
            model=model,
            tokenizer=tokenizer,
            texts=query_texts,
            device=device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pooling=args.pooling,
            prefix=args.query_prefix,
        )
        query_to_idx = {text: i for i, text in enumerate(query_texts)}

    results = []
    correct = 0
    for i, row in enumerate(tqdm(rows, desc="Candidate ranking")):
        if query_embeddings is not None:
            query_text = _build_history_text(row["history"], args.max_history_items)
            user_vec = query_embeddings[query_to_idx[query_text]]
        else:
            user_vec = _history_embedding(
                row=row,
                text_to_idx=text_to_idx,
                embeddings=item_embeddings,
                history_mode=args.history_mode,
                max_history_items=args.max_history_items,
            )

        best_key = None
        best_score = -1e18
        candidate_scores = {}
        for key, text in row["candidates"].items():
            idx = text_to_idx.get(text)
            score = -1e18 if idx is None else float(torch.dot(user_vec, item_embeddings[idx]).item())
            candidate_scores[key] = score
            if score > best_score:
                best_key = key
                best_score = score

        pred_text = row["candidates"].get(best_key, "") if best_key is not None else ""
        ok = _norm_text(pred_text) == _norm_text(row["answer"])
        correct += int(ok)
        results.append(
            {
                "index": i,
                "prediction": pred_text,
                "answer": row["answer"],
                "is_correct": bool(ok),
                "best_candidate_key": best_key,
                "best_score": best_score,
                "candidate_scores": candidate_scores,
            }
        )

    metrics = {
        "num_samples": len(rows),
        "accuracy_candidates": correct / max(len(rows), 1),
        "correct": correct,
        "model": model_path,
        "history_mode": args.history_mode,
        "max_history_items": args.max_history_items,
        "pooling": args.pooling,
        "max_length": args.max_length,
        "query_prefix": args.query_prefix if args.history_mode == "concat" else "",
    }
    out = {"metrics": metrics, "results": results}
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[result] accuracy_candidates={metrics['accuracy_candidates']:.4f} ({correct}/{len(rows)})")
    print(f"[save] {args.save_path}")


if __name__ == "__main__":
    main()
