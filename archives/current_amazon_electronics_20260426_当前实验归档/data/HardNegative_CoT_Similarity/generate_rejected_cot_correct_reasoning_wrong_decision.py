import argparse
import json
import os
import random
import re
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
DEFAULT_INPUT_JSON = os.path.join(REPO_ROOT, "Long_CoT_Generate", "train_long_cot_gt.json")
DEFAULT_OUTPUT_JSON = os.path.join(
    REPO_ROOT,
    "Long_CoT_Generate",
    "train_long_cot_gt_correct_reasoning_wrong_decision.json",
)
EMBEDDINGS_DIR = os.path.join(REPO_ROOT, "models", "embeddings")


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


def _normalize_decision(s: str, strip: bool = True) -> str:
    if s is None:
        return ""
    s = str(s)
    return s.strip() if strip else s


def _extract_recommended_from_cot4(cot4: str) -> str:
    if not cot4:
        return ""
    text = str(cot4)
    text = " ".join(text.replace("\n", " ").split())

    m = re.search(
        r"I recommend (?:the )?(.+?)(?:\s+as|\s+that|\s+which|\s+because|\.)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    m = re.search(
        r"most suitable recommendation is\s+(.+?)(?:\.|\s+This|\s+It\s+|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    m = re.search(
        r"most suitable item is\s+(.+?)(?:\.|,|\s+as|\s+It\s+|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    m = re.search(r"Recommendation Decision\s*:\s*(.+)$", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    return ""


def _get_decision_key(dp: Dict[str, Any], decision_key_by: str, decision_strip: bool) -> str:
    """
    Key used to decide whether two samples have the same final decision.
    """
    if decision_key_by == "recommendation_decision":
        return _normalize_decision(dp.get("recommendation_decision", ""), strip=decision_strip)

    long_cot = dp.get("long_cot_reasoning", {}) or {}
    cot4 = ""
    if isinstance(long_cot, dict):
        cot4 = long_cot.get("4", "") or ""

    if decision_key_by == "cot4_normalized":
        extracted = _extract_recommended_from_cot4(cot4)
        if extracted:
            return _normalize_decision(extracted, strip=decision_strip)
    return _normalize_decision(cot4, strip=decision_strip)


def _build_reasoning_123_text(long_cot_reasoning: Dict[str, Any]) -> str:
    """
    For retrieval similarity we embed only the reasoning parts (1/2/3).
    Scheme B: keep 1/2/3 from anchor, replace decision (4).
    """
    if not isinstance(long_cot_reasoning, dict):
        return ""
    parts: List[str] = []
    for k in ["1", "2", "3"]:
        v = long_cot_reasoning.get(k)
        if v:
            parts.append(str(v))
    if not parts:
        # Fallback: embed everything except "4"
        for k in sorted(
            long_cot_reasoning.keys(),
            key=lambda x: int(x) if str(x).isdigit() else str(x),
        ):
            if str(k) == "4":
                continue
            v = long_cot_reasoning.get(k)
            if v:
                parts.append(str(v))
    return "\n\n".join(parts).strip()


def _build_swapped_decision_long_cot_reasoning(
    anchor_long_cot: Dict[str, Any],
    neighbor_long_cot: Dict[str, Any],
    wrong_rec_fallback: str,
) -> Dict[str, Any]:
    """
    Scheme B:
      - keep anchor reasoning at ["1"], ["2"], ["3"]
      - replace decision at ["4"] from neighbor (or fallback)
    """
    out = dict(anchor_long_cot or {})
    if isinstance(neighbor_long_cot, dict) and neighbor_long_cot.get("4") is not None:
        out["4"] = neighbor_long_cot.get("4")
    else:
        # Keep a stable fallback sentence when neighbor cot4 is missing.
        out["4"] = f"Recommendation Decision: {wrong_rec_fallback}".strip()
    return out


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
    """
    Returns L2-normalized embeddings: (n, d)
    """
    model.eval()
    embs: List[torch.Tensor] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size if batch_size > 0 else 0
    for start in tqdm(
        range(0, len(texts), batch_size),
        total=total_batches,
        desc="Embedding batches",
    ):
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


def _pick_neighbors_different_decision(
    *,
    nn_idx: List[List[int]],
    decision_keys: List[str],
    self_i: int,
    need_k: int,
    topk_fallback: int,
    rng: random.Random,
    neighbor_selection: str,
) -> List[int]:
    """
    Pick neighbors from a precomputed nearest-neighbor list, enforcing:
      - not self
      - decision_key different from anchor
    """
    anchor_key = decision_keys[self_i]
    cand = []
    for j in nn_idx[self_i]:
        if j == self_i:
            continue
        if decision_keys[j] == anchor_key:
            continue
        cand.append(j)
        if len(cand) >= topk_fallback:
            break

    if not cand:
        return []

    if need_k <= 0:
        return []
    if len(cand) <= need_k:
        return cand
    if neighbor_selection == "top":
        return cand[:need_k]
    if neighbor_selection == "random_among_topk":
        return rng.sample(cand, k=need_k)
    raise ValueError(f"Unsupported neighbor_selection: {neighbor_selection}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", type=str, default=DEFAULT_INPUT_JSON)
    ap.add_argument("--output_json", type=str, default=DEFAULT_OUTPUT_JSON)
    ap.add_argument(
        "--replace_log_json",
        type=str,
        default="",
        help="Optional path for replacement log JSON. If empty, auto-derive from output_json.",
    )

    ap.add_argument("--embedding_model", type=str, default=DEFAULT_EMBEDDING_DIR)
    ap.add_argument("--embedding_prefix", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--pooling", type=str, choices=["cls", "mean"], default="mean")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1958)
    ap.set_defaults(decision_strip=True, local_files_only=True)
    ap.add_argument("--decision_strip", action="store_true", dest="decision_strip")
    ap.add_argument("--no_decision_strip", action="store_false", dest="decision_strip")
    ap.add_argument(
        "--decision_key_by",
        type=str,
        default="recommendation_decision",
        choices=["recommendation_decision", "cot4", "cot4_normalized"],
        help="How to compare whether two samples share the same final decision.",
    )
    ap.add_argument("--allow_online", action="store_false", dest="local_files_only")

    ap.add_argument("--num_rejected_per_anchor", type=int, default=1)
    ap.add_argument("--topk_neighbors", type=int, default=50, help="Top-k neighbors to query (before filtering).")
    ap.add_argument(
        "--neighbor_selection",
        type=str,
        default="random_among_topk",
        choices=["top", "random_among_topk"],
    )
    ap.add_argument("--use_faiss", action="store_true", help="Use faiss if available for faster global search.")
    ap.add_argument(
        "--max_all_size_exact",
        type=int,
        default=12000,
        help="If n <= this value and faiss disabled/unavailable, do exact cosine search (O(n^2)).",
    )
    ap.add_argument(
        "--candidate_subset_size",
        type=int,
        default=50000,
        help="When exact O(n^2) is too large and faiss is disabled, use a random subset as candidate pool.",
    )
    ap.add_argument(
        "--max_total_rejected",
        type=int,
        default=0,
        help="Cap the total number of generated rejected samples (0 means unlimited).",
    )
    ap.add_argument(
        "--min_candidates_after_filter",
        type=int,
        default=5,
        help="Minimum filtered candidates to allow random selection among them.",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    input_json = args.input_json
    output_json = args.output_json
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    if args.replace_log_json:
        replace_log_json = args.replace_log_json
    else:
        stem, ext = os.path.splitext(output_json)
        replace_log_json = f"{stem}_replacement_log{ext or '.json'}"
    os.makedirs(os.path.dirname(replace_log_json), exist_ok=True)

    print(f"[load] {input_json}")
    with open(input_json, "r", encoding="utf-8") as f:
        data_dict = json.load(f)
    samples: List[Dict[str, Any]] = list(data_dict.values())
    n = len(samples)
    print(f"[load] samples={n}")

    # Build texts for similarity (reasoning 1/2/3) and decision keys for filtering.
    sim_texts_all: List[str] = [""] * n
    decision_keys: List[str] = [""] * n
    for i, dp in tqdm(enumerate(samples), total=n, desc="Preparing keys/texts"):
        long_cot = dp.get("long_cot_reasoning", {}) or {}
        sim_texts_all[i] = _build_reasoning_123_text(long_cot)
        decision_keys[i] = _get_decision_key(dp, decision_key_by=args.decision_key_by, decision_strip=args.decision_strip)

    print(f"[embed_model] {args.embedding_model}")
    emb_path = args.embedding_model
    if os.path.isdir(emb_path):
        use_path = emb_path
        local_only = True
    else:
        use_path = emb_path
        local_only = args.local_files_only

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        use_path,
        trust_remote_code=True,
        local_files_only=local_only,
    )
    model = AutoModel.from_pretrained(
        use_path,
        trust_remote_code=True,
        local_files_only=local_only,
    ).to(device)

    all_embs = embed_texts(
        model=model,
        tokenizer=tokenizer,
        texts=sim_texts_all,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=args.pooling,
        embedding_prefix=args.embedding_prefix,
    )  # cpu tensor (n, d), normalized

    # Build neighbor lists (for each i, list of candidate neighbors ordered by similarity).
    faiss = None
    if args.use_faiss:
        try:
            import faiss  # type: ignore
        except Exception as e:
            print(f"[warn] faiss requested but unavailable, fallback to exact/subset. err={e}")
            faiss = None

    nn_idx: List[List[int]] = []
    # Search size: ask more than topk_neighbors because we'll filter same-decision later.
    topk_search = min(max(args.topk_neighbors * 5, args.topk_neighbors + 5), n)

    if args.use_faiss and faiss is not None:
        d = all_embs.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(all_embs.numpy())
        _, I = index.search(all_embs.numpy(), topk_search)
        nn_idx = I.tolist()
        print(f"[search] faiss topk_search={topk_search}")
    else:
        if n <= args.max_all_size_exact:
            sim_mat = torch.matmul(all_embs, all_embs.T)  # (n,n) cpu
            # For each row, take topk_search indices.
            _, I = torch.topk(sim_mat, k=min(topk_search, n), largest=True)
            nn_idx = I.tolist()
            print(f"[search] exact cosine topk_search={topk_search}")
        else:
            # Fallback: retrieve from a random subset candidate pool and rerank exactly.
            subset_size = min(args.candidate_subset_size, n)
            subset_idx = rng.sample(list(range(n)), k=subset_size)
            subset_embs = all_embs[subset_idx]
            sim_to_subset = torch.matmul(all_embs, subset_embs.T)  # (n, subset_size)
            take = min(topk_search, subset_size)
            _, I = torch.topk(sim_to_subset, k=take, largest=True)
            # Map subset local idx to global idx.
            nn_idx = [[subset_idx[j] for j in row] for row in I.tolist()]
            print(f"[search] subset cosine subset_size={subset_size} topk_search={take}")

    rejected_out: Dict[str, Any] = {}
    out_counter = 0
    replacement_log: Dict[str, Any] = {
        "summary": {
            "total_anchors": n,
            "replaced_records": 0,
            "not_replaced_anchors": 0,
        },
        "replaced": [],
        "not_replaced": [],
    }

    for i in tqdm(range(n), total=n, desc="Building rejected samples"):
        if args.max_total_rejected and out_counter >= args.max_total_rejected:
            break

        anchor_dp = samples[i]
        anchor_history = anchor_dp.get("history", [])
        anchor_candidates = anchor_dp.get("candidates", {})
        anchor_long_cot = anchor_dp.get("long_cot_reasoning", {}) or {}

        picked = _pick_neighbors_different_decision(
            nn_idx=nn_idx,
            decision_keys=decision_keys,
            self_i=i,
            need_k=args.num_rejected_per_anchor,
            topk_fallback=max(args.topk_neighbors, args.min_candidates_after_filter),
            rng=rng,
            neighbor_selection=args.neighbor_selection,
        )
        if not picked:
            replacement_log["not_replaced"].append(
                {
                    "anchor_index": i,
                    "reason": "no_different_decision_neighbor",
                }
            )
            continue

        anchor_rec = str(anchor_dp.get("recommendation_decision", "") or "").strip()
        replaced_for_anchor = 0
        skipped_same_decision = 0
        skipped_empty_wrong_rec = 0

        for j in picked:
            if args.max_total_rejected and out_counter >= args.max_total_rejected:
                break

            neighbor_dp = samples[j]
            neighbor_long_cot = neighbor_dp.get("long_cot_reasoning", {}) or {}
            wrong_rec = (
                neighbor_dp.get("recommendation_decision")
                or _extract_recommended_from_cot4((neighbor_long_cot or {}).get("4", "") if isinstance(neighbor_long_cot, dict) else "")
                or (neighbor_long_cot.get("4", "") if isinstance(neighbor_long_cot, dict) else "")
                or ""
            )
            wrong_rec = str(wrong_rec).strip()
            if not wrong_rec:
                skipped_empty_wrong_rec += 1
                continue
            if _normalize_decision(wrong_rec) == _normalize_decision(anchor_rec):
                # Ensure this sample is truly "wrong decision" vs anchor.
                skipped_same_decision += 1
                continue

            # Build swapped decision CoT: keep 1/2/3 from anchor, replace 4 from neighbor.
            new_long_cot = _build_swapped_decision_long_cot_reasoning(
                anchor_long_cot=anchor_long_cot,
                neighbor_long_cot=neighbor_long_cot,
                wrong_rec_fallback=wrong_rec,
            )

            record = {
                "history": anchor_history,
                "candidates": anchor_candidates,
                # For downstream DPO wrong_long branch, provide wrong decision here.
                "recommendation_decision": wrong_rec,
                "original_recommendation": wrong_rec,
                "long_cot_reasoning": new_long_cot,
            }
            # Important: do NOT add "status" field (avoid being treated as still_rejected).
            rejected_out[str(out_counter)] = record
            replacement_log["replaced"].append(
                {
                    "output_index": out_counter,
                    "anchor_index": i,
                    "neighbor_index": j,
                    "from_decision": anchor_rec,
                    "to_decision": wrong_rec,
                    "from_cot4": (anchor_long_cot.get("4", "") if isinstance(anchor_long_cot, dict) else ""),
                    "to_cot4": (new_long_cot.get("4", "") if isinstance(new_long_cot, dict) else ""),
                }
            )
            out_counter += 1
            replaced_for_anchor += 1

        if replaced_for_anchor == 0:
            replacement_log["not_replaced"].append(
                {
                    "anchor_index": i,
                    "reason": "all_picked_neighbors_filtered",
                    "picked_neighbors": len(picked),
                    "skipped_same_decision": skipped_same_decision,
                    "skipped_empty_wrong_rec": skipped_empty_wrong_rec,
                }
            )

    print(f"[done] rejected_out={len(rejected_out)}")
    print(f"[save] {output_json}")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(rejected_out, f, ensure_ascii=False, indent=2)

    replacement_log["summary"]["replaced_records"] = len(replacement_log["replaced"])
    replacement_log["summary"]["not_replaced_anchors"] = len(replacement_log["not_replaced"])
    print(f"[save_log] {replace_log_json}")
    with open(replace_log_json, "w", encoding="utf-8") as f:
        json.dump(replacement_log, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

