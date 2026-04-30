import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModel, AutoTokenizer


try:
    from tqdm import tqdm
except Exception:

    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
EMBEDDINGS_DIR = os.path.join(REPO_ROOT, "models", "embeddings")

DEFAULT_INPUT_JSON = os.path.join(REPO_ROOT, "Long_CoT_Generate", "train_long_cot_gt.json")
DEFAULT_OUTPUT_JSON = os.path.join(
    REPO_ROOT,
    "Long_CoT_Generate",
    "train_long_cot_gt_top_reason_decision_similarity.json",
)


def resolve_default_embedding_dir() -> str:
    candidates = [
        os.path.join(EMBEDDINGS_DIR, "bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "bge-base-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-base-en-v1.5"),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "config.json")):
            return c
    if os.path.isdir(EMBEDDINGS_DIR):
        for name in os.listdir(EMBEDDINGS_DIR):
            if "bge-large-en-v1.5" in name or "bge-base-en-v1.5" in name:
                p = os.path.join(EMBEDDINGS_DIR, name)
                if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
                    return p
    return "BAAI/bge-large-en-v1.5"


DEFAULT_EMBEDDING_DIR = resolve_default_embedding_dir()


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
    pooling: str,
    embedding_prefix: str = "",
) -> torch.Tensor:
    model.eval()
    embs: List[torch.Tensor] = []
    it = range(0, len(texts), batch_size)
    it = tqdm(it, desc=f"[embed] pooling={pooling}", total=(len(texts) + batch_size - 1) // batch_size)
    for start in it:
        chunk = texts[start : start + batch_size]
        chunk = [embedding_prefix + t for t in chunk]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        last_hidden = out.last_hidden_state
        if pooling == "cls":
            emb = last_hidden[:, 0, :]
        elif pooling == "mean":
            emb = _mean_pool(last_hidden, enc["attention_mask"])
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        embs.append(emb.detach().cpu())
    return torch.cat(embs, dim=0)


def _safe_get_long_cot(dp: Dict[str, Any]) -> Dict[str, Any]:
    lc = dp.get("long_cot_reasoning", {}) or {}
    return lc if isinstance(lc, dict) else {}


def _build_reasoning_123_text(long_cot: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k in ["1", "2", "3"]:
        v = long_cot.get(k)
        if v:
            parts.append(str(v))
    if not parts:
        for k in sorted(long_cot.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            if str(k) == "4":
                continue
            v = long_cot.get(k)
            if v:
                parts.append(str(v))
    return "\n\n".join(parts).strip()


def _build_decision_text(dp: Dict[str, Any], long_cot: Dict[str, Any]) -> str:
    # Prefer cot4 (often a full decision sentence), fallback to recommendation_decision/answer.
    cot4 = long_cot.get("4", "") if isinstance(long_cot, dict) else ""
    if cot4:
        return str(cot4).strip()
    rec = dp.get("recommendation_decision") or dp.get("answer") or ""
    return str(rec).strip()


def _load_json_dict(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON dict at {path}")
    return obj


def _save_json_dict(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Select top-N positive samples by reasoning–decision embedding similarity.")
    ap.add_argument("--input_json", type=str, default=DEFAULT_INPUT_JSON)
    ap.add_argument("--output_json", type=str, default=DEFAULT_OUTPUT_JSON)
    ap.add_argument("--top_n", type=int, default=4000, help="Number of samples to keep (top by similarity).")
    ap.add_argument("--min_reason_chars", type=int, default=30, help="Skip samples with too-short reasoning text.")
    ap.add_argument("--min_decision_chars", type=int, default=5, help="Skip samples with too-short decision text.")

    ap.add_argument("--embedding_model", type=str, default=DEFAULT_EMBEDDING_DIR)
    ap.add_argument("--embedding_prefix", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--pooling", type=str, choices=["cls", "mean"], default="mean")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.set_defaults(local_files_only=True)
    ap.add_argument("--allow_online", action="store_false", dest="local_files_only", help="Allow online download if model not found locally")
    ap.add_argument("--seed", type=int, default=1958)
    ap.add_argument(
        "--save_scores_json",
        type=str,
        default="",
        help="Optional: save (id, score) ranking to a json list for inspection.",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dict = _load_json_dict(args.input_json)
    keys = list(data_dict.keys())
    samples = [data_dict[k] for k in keys]

    reason_texts: List[str] = []
    decision_texts: List[str] = []
    keep_mask: List[bool] = []

    for dp in tqdm(samples, desc="[prep] build reason/decision texts"):
        if not isinstance(dp, dict):
            keep_mask.append(False)
            reason_texts.append("")
            decision_texts.append("")
            continue
        lc = _safe_get_long_cot(dp)
        r = _build_reasoning_123_text(lc)
        d = _build_decision_text(dp, lc)
        ok = (len(r) >= args.min_reason_chars) and (len(d) >= args.min_decision_chars)
        keep_mask.append(ok)
        reason_texts.append(r if ok else "")
        decision_texts.append(d if ok else "")

    valid_indices = [i for i, ok in enumerate(keep_mask) if ok]
    if not valid_indices:
        raise RuntimeError("No valid samples after min-length filtering. Please lower min_*_chars.")

    reason_valid = [reason_texts[i] for i in valid_indices]
    decision_valid = [decision_texts[i] for i in valid_indices]

    emb_path = args.embedding_model
    if os.path.isdir(emb_path):
        use_path = emb_path
        local_only = True
    else:
        use_path = emb_path
        local_only = args.local_files_only

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(use_path, trust_remote_code=True, local_files_only=local_only)
    model = AutoModel.from_pretrained(use_path, trust_remote_code=True, local_files_only=local_only).to(device)

    print(f"[embed] valid_samples={len(valid_indices)} pooling={args.pooling} max_length={args.max_length}")
    reason_embs = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=reason_valid,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=args.pooling,
        embedding_prefix=args.embedding_prefix,
    )
    decision_embs = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=decision_valid,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=args.pooling,
        embedding_prefix=args.embedding_prefix,
    )

    # cosine similarity because embeddings are normalized
    sims = (reason_embs * decision_embs).sum(dim=1)  # (m,)
    sims_list = sims.tolist()

    ranked = sorted(
        [(valid_indices[i], float(sims_list[i])) for i in range(len(valid_indices))],
        key=lambda t: t[1],
        reverse=True,
    )
    top_n = min(max(1, int(args.top_n)), len(ranked))
    chosen_ranked = ranked[:top_n]

    out: Dict[str, Any] = {}
    scores_out: List[Dict[str, Any]] = []
    for out_i, (idx, score) in enumerate(chosen_ranked):
        k = keys[idx]
        out[str(out_i)] = data_dict[k]
        scores_out.append({"orig_key": k, "score": score})

    print(f"[select] top_n={top_n} out={len(out)} score_max={chosen_ranked[0][1]:.4f} score_min={chosen_ranked[-1][1]:.4f}")
    _save_json_dict(args.output_json, out)
    print(f"[save] {args.output_json}")

    if args.save_scores_json and str(args.save_scores_json).strip():
        p = args.save_scores_json
        os.makedirs(os.path.dirname(p) if os.path.dirname(p) else ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(scores_out, f, ensure_ascii=False, indent=2)
        print(f"[save] {p}")


if __name__ == "__main__":
    main()

