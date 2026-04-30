import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
try:
    import wandb
except Exception:
    wandb = None

from data_utils import (
    BERT4RecTrainDataset,
    SASRecTrainDataset,
    build_item_vocab,
    encode_rows,
    load_test_prompt_formatted,
    load_train_prompt,
)
from models import BERT4Rec, SASRec


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["sasrec", "bert4rec"], required=True)
    ap.add_argument("--train_json", type=str, default="../train_prompt.json")
    ap.add_argument("--test_json", type=str, default="../test_prompt_formatted.json")
    ap.add_argument("--output_dir", type=str, default="../models/seqrec_baselines")
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--mask_prob", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1958)
    ap.add_argument("--wandb_project", type=str, default="recommendation-system-baseline-models")
    ap.add_argument("--wandb_run_name", type=str, default="")
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    # Recommended baseline defaults for sequence recommendation.
    if args.model == "sasrec":
        if args.lr is None:
            args.lr = 5e-4
        if args.batch_size is None:
            args.batch_size = 256
        if args.epochs is None:
            args.epochs = 5
        if args.dropout is None:
            args.dropout = 0.3
    else:
        if args.lr is None:
            args.lr = 2e-4
        if args.batch_size is None:
            args.batch_size = 256
        if args.epochs is None:
            args.epochs = 5
        if args.dropout is None:
            args.dropout = 0.2

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = args.wandb_run_name.strip() if args.wandb_run_name else f"{args.model}-len{args.max_len}"
    if args.wandb_mode != "disabled" and wandb is not None:
        os.environ["WANDB_PROJECT"] = args.wandb_project
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            mode=args.wandb_mode,
            config={
                "model": args.model,
                "max_len": args.max_len,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "dropout": args.dropout,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "grad_clip": args.grad_clip,
                "mask_prob": args.mask_prob,
                "seed": args.seed,
            },
        )
    elif args.wandb_mode != "disabled" and wandb is None:
        print("[warn] wandb is not installed. Continue without wandb logging.")
        args.wandb_mode = "disabled"

    train_rows = load_train_prompt(args.train_json)
    test_rows = load_test_prompt_formatted(args.test_json)
    vocab = build_item_vocab(train_rows, test_rows)
    train_enc = encode_rows(train_rows, vocab)

    if args.model == "sasrec":
        ds = SASRecTrainDataset(train_enc, max_len=args.max_len)
        model = SASRec(
            num_items=vocab.size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            max_len=args.max_len,
            dropout=args.dropout,
        ).to(device)
    else:
        ds = BERT4RecTrainDataset(
            train_enc,
            max_len=args.max_len,
            mask_token_id=1,
            mask_prob=args.mask_prob,
        )
        model = BERT4Rec(
            num_items=vocab.size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            max_len=args.max_len,
            dropout=args.dropout,
        ).to(device)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
    )
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(dl) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optim,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(
        f"[config] model={args.model} max_len={args.max_len} d_model={args.d_model} "
        f"layers={args.n_layers} heads={args.n_heads} dropout={args.dropout} "
        f"batch_size={args.batch_size} epochs={args.epochs} lr={args.lr} "
        f"weight_decay={args.weight_decay} warmup_ratio={args.warmup_ratio}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(dl, desc=f"[train] {args.model} epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            optim.zero_grad()
            input_ids = batch["input_ids"].to(device)
            if args.model == "sasrec":
                target = batch["target_id"].to(device)
                logits = model.logits_last(input_ids)
                loss = F.cross_entropy(logits, target)
            else:
                labels = batch["labels"].to(device)
                logits_all = model.logits_all(input_ids)  # (b,s,vocab)
                loss = F.cross_entropy(
                    logits_all.reshape(-1, logits_all.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            scheduler.step()
            total_loss += float(loss.item())
            current_lr = float(scheduler.get_last_lr()[0])
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{current_lr:.2e}"})
            if args.wandb_mode != "disabled":
                wandb.log(
                    {
                        "train/loss_step": float(loss.item()),
                        "train/lr": current_lr,
                        "train/epoch": epoch,
                        "train/step_in_epoch": step,
                    }
                )
        avg_loss = total_loss / max(len(dl), 1)
        print(f"[epoch {epoch}] avg_loss={avg_loss:.6f}")
        if args.wandb_mode != "disabled":
            wandb.log({"train/loss_epoch": avg_loss, "train/epoch_end": epoch})

    out_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = {
        "model": args.model,
        "state_dict": model.state_dict(),
        "config": {
            "num_items": vocab.size,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "max_len": args.max_len,
            "dropout": args.dropout,
        },
        "training_args": {
            "train_json": args.train_json,
            "test_json_for_vocab": args.test_json,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "grad_clip": args.grad_clip,
            "mask_prob": args.mask_prob,
            "seed": args.seed,
        },
    }
    torch.save(ckpt, os.path.join(out_dir, "model.pt"))
    save_json(os.path.join(out_dir, "vocab.json"), {"id2item": vocab.id2item})
    print(f"[save] {os.path.join(out_dir, 'model.pt')}")
    print(f"[save] {os.path.join(out_dir, 'vocab.json')}")
    if args.wandb_mode != "disabled":
        wandb.finish()


if __name__ == "__main__":
    main()

