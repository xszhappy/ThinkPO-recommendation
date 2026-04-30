import argparse
import html
import json
import os
import re

import torch
from tqdm import tqdm

from data_utils import build_item_vocab, encode_rows, load_test_prompt_formatted, load_train_prompt
from models import BERT4Rec, SASRec


def _norm(s: str) -> str:
    s = html.unescape(str(s))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["id2item"]


def build_model(model_name: str, cfg: dict):
    if model_name == "sasrec":
        return SASRec(
            num_items=cfg["num_items"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            max_len=cfg["max_len"],
            dropout=cfg["dropout"],
        )
    return BERT4Rec(
        num_items=cfg["num_items"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        max_len=cfg["max_len"],
        dropout=cfg["dropout"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--train_json", type=str, default="../train_prompt.json")
    ap.add_argument("--test_json", type=str, default="../test_prompt_formatted.json")
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--save_path", type=str, default="../Reasoning_Eval/results/eval_seqrec_baseline_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(args.model_dir, "model.pt"), map_location="cpu")
    model = build_model(ckpt["model"], ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # Rebuild vocab index exactly from saved vocab.
    id2item = load_vocab(os.path.join(args.model_dir, "vocab.json"))
    item2id = {x: i for i, x in enumerate(id2item)}
    # Encode test rows by this vocab.
    test_rows = load_test_prompt_formatted(args.test_json)
    test_enc = []
    for r in test_rows:
        hist = [item2id.get(x, 0) for x in r["history"]]
        cands = {k: item2id.get(v, 0) for k, v in r["candidates"].items()}
        test_enc.append(
            {
                "history_ids": hist,
                "candidate_ids": cands,
                "answer_text": r["answer"],
                "candidates_text": r["candidates"],
            }
        )

    results = []
    correct = 0
    valid = 0
    for i, r in enumerate(tqdm(test_enc, desc="[eval] candidate ranking")):
        hist_ids = r["history_ids"][-args.max_len :]
        if ckpt["model"] == "bert4rec":
            hist_ids = r["history_ids"][-(args.max_len - 1) :]
            seq = hist_ids + [1]
        else:
            seq = hist_ids
        pad = [0] * (args.max_len - len(seq))
        if ckpt["model"] == "sasrec":
            input_ids = torch.tensor([seq + pad], dtype=torch.long, device=device)
        else:
            input_ids = torch.tensor([pad + seq], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model.logits_last(input_ids).squeeze(0)  # (vocab,)
        best_key = None
        best_score = -1e18
        for ck, cid in r["candidate_ids"].items():
            score = float(logits[cid].item()) if cid > 0 else -1e18
            if score > best_score:
                best_score = score
                best_key = ck

        pred_text = r["candidates_text"].get(best_key, "") if best_key is not None else ""
        ok = _norm(pred_text) == _norm(r["answer_text"])
        valid += 1
        correct += int(ok)
        results.append(
            {
                "index": i,
                "prediction": pred_text,
                "answer": r["answer_text"],
                "is_correct": bool(ok),
                "best_candidate_key": best_key,
                "best_score": best_score,
            }
        )

    acc = correct / max(valid, 1)
    metrics = {"num_samples": valid, "accuracy_candidates": acc, "correct": correct}
    out = {"metrics": metrics, "results": results}
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[result] accuracy_candidates={acc:.4f} ({correct}/{valid})")
    print(f"[save] {args.save_path}")


if __name__ == "__main__":
    main()

