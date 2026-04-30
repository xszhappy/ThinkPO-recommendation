import html
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


def _norm_item(s: str) -> str:
    if s is None:
        return ""
    s = html.unescape(str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_numbered_items(text: str) -> List[str]:
    """
    Parse strings like:
      "1). item A 2). item B 3). item C"
    """
    if text is None:
        return []
    s = html.unescape(str(text)).strip()
    if not s:
        return []
    parts = re.split(r"\s+\d+\)\.\s*", " " + s)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(_norm_item(p))
    return out


def load_train_prompt(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    rows = list(obj.values()) if isinstance(obj, dict) else obj
    out = []
    for r in rows:
        hist = r.get("history", [])
        if isinstance(hist, str):
            hist = _split_numbered_items(hist)
        else:
            hist = [_norm_item(x) for x in hist]
        cands = r.get("candidates", {})
        if isinstance(cands, str):
            cand_list = _split_numbered_items(cands)
            cands = {str(i + 1): x for i, x in enumerate(cand_list)}
        else:
            cands = {str(k): _norm_item(v) for k, v in cands.items()}
        ans = _norm_item(r.get("answer", ""))
        out.append({"history": hist, "candidates": cands, "answer": ans})
    return out


def load_test_prompt_formatted(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    rows = list(obj.values()) if isinstance(obj, dict) else obj
    out = []
    for r in rows:
        hist = r.get("history", [])
        hist = [_norm_item(x) for x in hist]
        cands = {str(k): _norm_item(v) for k, v in r.get("candidates", {}).items()}
        ans = _norm_item(r.get("answer", ""))
        out.append({"history": hist, "candidates": cands, "answer": ans})
    return out


@dataclass
class ItemVocab:
    item2id: Dict[str, int]
    id2item: List[str]

    @property
    def size(self) -> int:
        return len(self.id2item)


def build_item_vocab(train_rows: List[Dict], test_rows: List[Dict]) -> ItemVocab:
    items = set()
    for r in train_rows:
        items.update(r["history"])
        items.update(r["candidates"].values())
        if r["answer"]:
            items.add(r["answer"])
    for r in test_rows:
        items.update(r["history"])
        items.update(r["candidates"].values())
        if r["answer"]:
            items.add(r["answer"])
    id2item = ["<PAD>", "<MASK>"] + sorted(x for x in items if x)
    item2id = {x: i for i, x in enumerate(id2item)}
    return ItemVocab(item2id=item2id, id2item=id2item)


def encode_rows(rows: List[Dict], vocab: ItemVocab) -> List[Dict]:
    out = []
    for r in rows:
        hist_ids = [vocab.item2id[x] for x in r["history"] if x in vocab.item2id]
        cand_ids = {k: vocab.item2id[v] for k, v in r["candidates"].items() if v in vocab.item2id}
        ans_id = vocab.item2id.get(r["answer"], 0)
        out.append(
            {
                "history_ids": hist_ids,
                "candidate_ids": cand_ids,
                "answer_id": ans_id,
                "answer_text": r["answer"],
            }
        )
    return out


class SASRecTrainDataset(Dataset):
    def __init__(self, rows: List[Dict], max_len: int):
        self.max_len = max_len
        pairs = []
        for r in rows:
            seq = list(r["history_ids"])
            if r["answer_id"] > 0:
                seq = seq + [r["answer_id"]]
            if len(seq) < 2:
                continue
            for t in range(1, len(seq)):
                pairs.append((seq[:t], seq[t]))
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        prefix, target = self.pairs[idx]
        x = prefix[-self.max_len :]
        pad = [0] * (self.max_len - len(x))
        return {
            "input_ids": torch.tensor(x + pad, dtype=torch.long),
            "target_id": torch.tensor(target, dtype=torch.long),
        }


class BERT4RecTrainDataset(Dataset):
    def __init__(self, rows: List[Dict], max_len: int, mask_token_id: int, mask_prob: float = 0.2):
        self.max_len = max_len
        self.mask_token_id = mask_token_id
        self.mask_prob = mask_prob
        seqs = []
        for r in rows:
            if r["history_ids"] and r["answer_id"] > 0:
                seqs.append((list(r["history_ids"]), r["answer_id"]))
        self.seqs = seqs

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        history, target = self.seqs[idx]
        hist = history[-(self.max_len - 1) :]
        corrupted = hist + [self.mask_token_id]
        labels = [-100] * len(hist) + [target]
        pad_n = self.max_len - len(corrupted)
        return {
            "input_ids": torch.tensor([0] * pad_n + corrupted, dtype=torch.long),
            "labels": torch.tensor([-100] * pad_n + labels, dtype=torch.long),
        }

