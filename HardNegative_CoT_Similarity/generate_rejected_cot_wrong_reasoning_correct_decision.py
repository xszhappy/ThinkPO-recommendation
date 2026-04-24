import argparse
import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List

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
    "train_long_cot_gt_wrong_reasoning_correct_decision.json",
)
EMBEDDINGS_DIR = os.path.join(REPO_ROOT, "models", "embeddings")


def resolve_default_embedding_dir() -> str:
    """
    Auto-detect a locally-copied embedding folder.

    Your local copy might be either:
      1) models/embeddings/bge-large-en-v1.5        (model repo root)
      2) models/embeddings/models--BAAI--bge-large-en-v1.5 (HF cache-style root)
      3) models/embeddings/bge-base-en-v1.5         (fallback: base size)
      4) models/embeddings/models--BAAI--bge-base-en-v1.5
    """
    candidates = [
        os.path.join(EMBEDDINGS_DIR, "bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-large-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "bge-base-en-v1.5"),
        os.path.join(EMBEDDINGS_DIR, "models--BAAI--bge-base-en-v1.5"),
    ]

    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "config.json")):
            return c

    # Fallback: pick any folder that looks like the embedding model.
    if os.path.isdir(EMBEDDINGS_DIR):
        for name in os.listdir(EMBEDDINGS_DIR):
            if "bge-large-en-v1.5" in name or "bge-base-en-v1.5" in name:
                p = os.path.join(EMBEDDINGS_DIR, name)
                if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
                    return p

    # If nothing exists locally, fall back to the official repo id.
    return "BAAI/bge-large-en-v1.5"


DEFAULT_EMBEDDING_DIR = resolve_default_embedding_dir()


def _normalize_decision(s: str, strip: bool = True) -> str:
    if s is None:
        return ""
    s = str(s)
    return s.strip() if strip else s


def _get_group_key(dp: Dict[str, Any], group_by: str, decision_strip: bool) -> str:
    """
    Return grouping key for neighbor retrieval.

    Why this exists:
      - long_cot_reasoning["4"] is often free-form text and may be almost unique per sample,
        which makes exact-match grouping degenerate (group size ~= 1).
      - recommendation_decision is usually a more stable label for grouping.
    """
    if group_by == "recommendation_decision":
        return _normalize_decision(dp.get("recommendation_decision", ""), strip=decision_strip)

    long_cot = dp.get("long_cot_reasoning", {})
    decision_text = ""
    if isinstance(long_cot, dict):
        decision_text = long_cot.get("4", "") or ""

    if group_by == "cot4_normalized":
        # Heuristic extraction to make grouping robust when cot4 is a full sentence
        # and differs in wording across samples.
        extracted = _extract_recommended_from_cot4(decision_text)
        if extracted:
            return _normalize_decision(extracted, strip=decision_strip)
        # Fallback: strip whitespace only.
        return _normalize_decision(decision_text, strip=decision_strip)

    return _normalize_decision(decision_text, strip=decision_strip)


def _extract_recommended_from_cot4(cot4: str) -> str:
    """
    Extract a stable recommendation label from long/free-form cot4.

    In your dataset, cot4 usually contains phrases like:
      - "Recommendation Decision: ... I recommend the <ITEM> ..."
      - "most suitable recommendation is <ITEM>."
      - "most suitable item is <ITEM>."

    Returns empty string if nothing could be extracted.
    """
    if not cot4:
        return ""

    text = str(cot4)
    # Normalize whitespace first.
    text = " ".join(text.replace("\n", " ").split())

    # Prefer common explicit patterns.
    # 1) I recommend the <ITEM> as/that/which/...
    m = re.search(r"I recommend (?:the )?(.+?)(?:\s+as|\s+that|\s+which|\s+because|\.)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # 2) most suitable recommendation is <ITEM>
    m = re.search(
        r"most suitable recommendation is\s+(.+?)(?:\.|\s+This|\s+It\s+|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()

    # 3) most suitable item is <ITEM>
    m = re.search(r"most suitable item is\s+(.+?)(?:\.|,|\s+as|\s+It\s+|$)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # 4) Recommendation Decision: ... (fallback: try tail after colon)
    m = re.search(r"Recommendation Decision\s*:\s*(.+)$", text, flags=re.IGNORECASE)
    if m:
        tail = m.group(1).strip()
        return tail

    return ""


def _build_cot_parts_text(long_cot_reasoning: Dict[str, Any]) -> str:
    """
    For retrieval similarity we only embed non-decision CoT parts.
    Scheme A: replace 1/2/3 and keep 4 from anchor.
    """
    if not isinstance(long_cot_reasoning, dict):
        return ""
    parts: List[str] = []
    # Usually keys are "1","2","3","4". Keep it robust.
    for k in ["1", "2", "3"]:
        v = long_cot_reasoning.get(k)
        if v:
            parts.append(str(v))
    # Fallback: if 1/2/3 missing, embed everything except "4".
    if not parts:
        for k in sorted(long_cot_reasoning.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            if str(k) == "4":
                continue
            v = long_cot_reasoning.get(k)
            if v:
                parts.append(str(v))
    return "\n\n".join(parts).strip()


def _build_replaced_long_cot_reasoning(
    anchor_long_cot: Dict[str, Any],
    neighbor_long_cot: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Scheme A:
      - keep anchor decision at ["4"]
      - replace ["1"], ["2"], ["3"] from neighbor
    """
    out = dict(anchor_long_cot or {})
    for k in ["1", "2", "3"]:
        if isinstance(neighbor_long_cot, dict) and neighbor_long_cot.get(k):
            out[k] = neighbor_long_cot[k]
    # Ensure decision is preserved.
    if isinstance(anchor_long_cot, dict) and anchor_long_cot.get("4") is not None:
        out["4"] = anchor_long_cot["4"]
    return out


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (b, s, 1)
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
        # last_hidden_state: (b, s, d)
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


def build_neighbor_selection(
    similarity_scores: torch.Tensor,
    self_indices: List[int],
    topk: int,
    num_rejected_per_anchor: int,
    rng: random.Random,
    neighbor_selection: str = "top",
) -> List[List[int]]:
    """
    similarity_scores: (n, n) with cosine similarity. Must be on CPU.
    For each anchor i, return neighbor indices (excluding self), length = num_rejected_per_anchor.
    """
    n = similarity_scores.shape[0]
    selected: List[List[int]] = []
    for i in range(n):
        row = similarity_scores[i]  # (n,)
        # Exclude self by setting to very small
        row = row.clone()
        row[i] = -1e9
        # Get candidate topk indices.
        _, cand_idx = torch.topk(row, k=min(topk, n - 1), largest=True)
        cand = cand_idx.tolist()
        if not cand:
            selected.append([])
            continue
        if num_rejected_per_anchor <= len(cand):
            if neighbor_selection == "top":
                selected.append(cand[:num_rejected_per_anchor])
            elif neighbor_selection == "random_among_topk":
                chosen = rng.sample(cand, k=num_rejected_per_anchor)
                selected.append(chosen)
            else:
                raise ValueError(f"Unsupported neighbor_selection: {neighbor_selection}")
        else:
            selected.append(cand)
    return selected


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
    # For "finer similarity", use a longer truncation window by default.
    ap.add_argument("--max_length", type=int, default=512)
    # For "finer similarity", mean pooling is typically more stable than cls.
    ap.add_argument("--pooling", type=str, choices=["cls", "mean"], default="mean")

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1958)
    ap.set_defaults(decision_strip=True, local_files_only=True)
    ap.add_argument("--decision_strip", action="store_true", dest="decision_strip", help="Enable .strip() for decision comparison (default)")
    ap.add_argument("--no_decision_strip", action="store_false", dest="decision_strip", help="Disable .strip() for decision comparison")
    ap.add_argument(
        "--group_by",
        type=str,
        default="recommendation_decision",
        choices=["recommendation_decision", "cot4", "cot4_normalized"],
        help=(
            "How to group samples before retrieval. "
            "Default uses recommendation_decision (more stable). "
            "cot4 groups by long_cot_reasoning['4'] (may be almost unique). "
            "cot4_normalized tries to extract a stable label from cot4 for grouping."
        ),
    )
    # local_files_only defaults to True; use --allow_online to permit downloads
    ap.add_argument("--allow_online", action="store_false", dest="local_files_only", help="Allow online download if model not found locally")

    # "Extend search" (more candidates) + "finer similarity" (mean pooling) are done via these defaults.
    ap.add_argument("--num_rejected_per_anchor", type=int, default=1)
    ap.add_argument("--topk_neighbors", type=int, default=50)
    ap.add_argument("--neighbor_selection", type=str, default="random_among_topk", choices=["top", "random_among_topk"])

    ap.add_argument("--use_faiss", action="store_true", help="Use faiss if available for large groups")
    ap.add_argument("--max_group_size_exact", type=int, default=20000, help="Exact search threshold per decision group")
    ap.add_argument("--candidate_subset_size", type=int, default=50000, help="Fallback subset size for huge groups when faiss is disabled")
    ap.add_argument(
        "--group_stats_only",
        action="store_true",
        help="Only compute and print group size statistics (no embedding/model download).",
    )
    ap.add_argument(
        "--max_total_rejected",
        type=int,
        default=0,
        help="Cap the total number of generated rejected samples (0 means unlimited).",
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

    device = torch.device(args.device)
    print(f"[load] {input_json}")
    with open(input_json, "r", encoding="utf-8") as f:
        data_dict = json.load(f)
    samples: List[Dict[str, Any]] = list(data_dict.values())
    print(f"[load] samples={len(samples)}")

    # Grouping.
    groups: Dict[str, List[int]] = defaultdict(list)
    sim_texts_all: List[str] = [""] * len(samples)

    for i, dp in tqdm(enumerate(samples), total=len(samples), desc="Grouping samples"):
        group_key = _get_group_key(dp, group_by=args.group_by, decision_strip=args.decision_strip)
        groups[group_key].append(i)
        if not args.group_stats_only:
            long_cot = dp.get("long_cot_reasoning", {})
            sim_texts_all[i] = _build_cot_parts_text(long_cot)

    print(f"[group] group_by={args.group_by} groups={len(groups)}")
    if args.group_stats_only:
        group_sizes = [len(v) for v in groups.values()]
        num_ge2 = sum(1 for s in group_sizes if s >= 2)
        num_ge3 = sum(1 for s in group_sizes if s >= 3)
        if group_sizes:
            print(
                f"[group_stats] n_groups={len(group_sizes)} "
                f"min={min(group_sizes)} max={max(group_sizes)} "
                f"num_ge2={num_ge2} num_ge3={num_ge3}"
            )
        else:
            print("[group_stats] empty")
        top = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:5]
        for k, idxs in top:
            preview = k.replace("\n", " ")[:120]
            print(f"[group_top] size={len(idxs)} key_preview={preview!r}")
        return

    print(f"[embed_model] {args.embedding_model}")
    emb_path = args.embedding_model
    if os.path.isdir(emb_path):
        use_path = emb_path
        local_only = True
    else:
        use_path = emb_path
        local_only = args.local_files_only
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

    # Output rejected records.
    rejected_out: Dict[str, Any] = {}
    out_counter = 0
    replacement_log: Dict[str, Any] = {
        "summary": {
            "total_anchors": len(samples),
            "replaced_records": 0,
            "not_replaced_anchors": 0,
        },
        "replaced": [],
        "not_replaced": [],
    }

    faiss = None
    if args.use_faiss:
        try:
            import faiss  # type: ignore
        except Exception as e:
            print(f"[warn] faiss requested but unavailable, fallback to exact/subset. err={e}")
            faiss = None

    group_items = list(groups.items())
    if args.max_total_rejected and args.max_total_rejected > 0:
        rng.shuffle(group_items)

    stop_all = False

    for decision_text, idx_list in tqdm(group_items, total=len(group_items), desc="Processing groups"):
        n = len(idx_list)
        if n < 2:
            continue

        group_texts = [sim_texts_all[i] for i in idx_list]
        group_embs = embed_texts(
            model=model,
            tokenizer=tokenizer,
            texts=group_texts,
            device=device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pooling=args.pooling,
            embedding_prefix=args.embedding_prefix,
        )

        if args.use_faiss and faiss is not None:
            d = group_embs.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(group_embs.numpy())
            topk_search = min(args.topk_neighbors + 1, n)
            nn_idx = index.search(group_embs.numpy(), topk_search)[1]
            neighbors_per_anchor: List[List[int]] = []
            for qi in range(n):
                cand = nn_idx[qi]
                cand2 = [j for j in cand if j != qi]
                if not cand2:
                    neighbors_per_anchor.append([])
                elif args.num_rejected_per_anchor <= len(cand2):
                    if args.neighbor_selection == "top":
                        neighbors_per_anchor.append(cand2[: args.num_rejected_per_anchor])
                    else:
                        neighbors_per_anchor.append(
                            rng.sample(cand2, k=args.num_rejected_per_anchor)
                        )
                else:
                    neighbors_per_anchor.append(cand2)
        else:
            if n <= args.max_group_size_exact:
                sim_mat = torch.matmul(group_embs, group_embs.T)
                neighbors_per_anchor = build_neighbor_selection(
                    similarity_scores=sim_mat,
                    self_indices=list(range(n)),
                    topk=args.topk_neighbors,
                    num_rejected_per_anchor=args.num_rejected_per_anchor,
                    rng=rng,
                    neighbor_selection=args.neighbor_selection,
                )
            else:
                # Approximate search for very large groups:
                # 1) Retrieve a larger candidate pool from a random subset.
                # 2) Rerank candidates using exact cosine similarity with full group embeddings.
                subset_size = min(args.candidate_subset_size, n)
                subset_local = rng.sample(list(range(n)), k=subset_size)
                subset_embs = group_embs[subset_local]
                sim_to_subset = torch.matmul(group_embs, subset_embs.T)  # (n, subset_size)

                # Candidate pool can be larger than topk_neighbors for a finer selection.
                candidate_pool_factor = 5
                topm = min(args.topk_neighbors * candidate_pool_factor, subset_size - 1)

                neighbors_per_anchor = []
                for qi in range(n):
                    row = sim_to_subset[qi]
                    if qi in subset_local:
                        row = row.clone()
                        row[subset_local.index(qi)] = -1e9

                    if topm <= 0:
                        neighbors_per_anchor.append([])
                        continue

                    _, top_idx = torch.topk(row, k=topm, largest=True)
                    cand_local = [subset_local[j] for j in top_idx.tolist()]

                    if not cand_local:
                        neighbors_per_anchor.append([])
                        continue

                    # Rerank using exact similarity to candidates from full group embeddings.
                    cand_embs = group_embs[cand_local]  # (k, d)
                    anchor_emb = group_embs[qi].unsqueeze(0)  # (1, d)
                    cand_scores = torch.matmul(anchor_emb, cand_embs.T).squeeze(0)  # (k,)

                    # Take top-k candidates by score for selection, then (optionally) randomize among them.
                    take_k = min(args.topk_neighbors, len(cand_local))
                    _, cand_order = torch.topk(cand_scores, k=take_k, largest=True)
                    ranked_cand = [cand_local[j] for j in cand_order.tolist()]

                    if args.num_rejected_per_anchor <= len(ranked_cand):
                        if args.neighbor_selection == "top":
                            neighbors_per_anchor.append(ranked_cand[: args.num_rejected_per_anchor])
                        else:
                            neighbors_per_anchor.append(rng.sample(ranked_cand, k=args.num_rejected_per_anchor))
                    else:
                        neighbors_per_anchor.append(ranked_cand)

        for anchor_local_pos, neighbor_local_positions in enumerate(neighbors_per_anchor):
            anchor_global_i = idx_list[anchor_local_pos]
            anchor_dp = samples[anchor_global_i]

            anchor_history = anchor_dp.get("history", [])
            anchor_candidates = anchor_dp.get("candidates", {})
            anchor_rec_decision = anchor_dp.get(
                "recommendation_decision",
                (anchor_dp.get("long_cot_reasoning", {}) or {}).get("4", ""),
            )
            anchor_long_cot = anchor_dp.get("long_cot_reasoning", {}) or {}
            replaced_for_anchor = 0

            if not neighbor_local_positions:
                replacement_log["not_replaced"].append(
                    {
                        "anchor_index": anchor_global_i,
                        "reason": "no_neighbor_in_group",
                        "group_key": decision_text,
                    }
                )
                continue

            for neighbor_local_pos in neighbor_local_positions:
                neighbor_global_i = idx_list[neighbor_local_pos]
                neighbor_dp = samples[neighbor_global_i]
                neighbor_long_cot = neighbor_dp.get("long_cot_reasoning", {}) or {}

                new_long_cot = _build_replaced_long_cot_reasoning(
                    anchor_long_cot=anchor_long_cot,
                    neighbor_long_cot=neighbor_long_cot,
                )

                record = {
                    "history": anchor_history,
                    "candidates": anchor_candidates,
                    "recommendation_decision": anchor_rec_decision,
                    "long_cot_reasoning": new_long_cot,
                }
                rejected_out[str(out_counter)] = record
                replacement_log["replaced"].append(
                    {
                        "output_index": out_counter,
                        "anchor_index": anchor_global_i,
                        "neighbor_index": neighbor_global_i,
                        "decision": anchor_rec_decision,
                        "from_reasoning_1": (anchor_long_cot.get("1", "") if isinstance(anchor_long_cot, dict) else ""),
                        "from_reasoning_2": (anchor_long_cot.get("2", "") if isinstance(anchor_long_cot, dict) else ""),
                        "from_reasoning_3": (anchor_long_cot.get("3", "") if isinstance(anchor_long_cot, dict) else ""),
                        "to_reasoning_1": (new_long_cot.get("1", "") if isinstance(new_long_cot, dict) else ""),
                        "to_reasoning_2": (new_long_cot.get("2", "") if isinstance(new_long_cot, dict) else ""),
                        "to_reasoning_3": (new_long_cot.get("3", "") if isinstance(new_long_cot, dict) else ""),
                    }
                )
                out_counter += 1
                replaced_for_anchor += 1

                if args.max_total_rejected and out_counter >= args.max_total_rejected:
                    stop_all = True
                    break
            if replaced_for_anchor == 0:
                replacement_log["not_replaced"].append(
                    {
                        "anchor_index": anchor_global_i,
                        "reason": "all_neighbors_filtered_or_empty",
                        "group_key": decision_text,
                    }
                )
            if stop_all:
                break
        if stop_all:
            break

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


