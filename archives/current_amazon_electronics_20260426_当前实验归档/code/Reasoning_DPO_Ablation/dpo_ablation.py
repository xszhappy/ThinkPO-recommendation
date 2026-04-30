import os
import random
import json

import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

import fire


random.seed(1958)


def train(
    # path
    output_dir="../models/dpo_ablation_qwen2.5_7b",
    logging_dir="../models/dpo_ablation_qwen2.5_7b/logs",
    base_model_name="../models/Qwen2.5-7B-Instruct",
    sft_model_path="../models/sft_qwen2.5_7b/final_checkpoint",
    long_cot_dataset="../Long_CoT_Generate/train_long_cot_gt.json",
    short_cot_dataset="../Short_CoT_Generate/train_short_cot_gt.json",
    rejected_dataset="../Long_CoT_Generate/train_long_cot_gt_wrong_reasoning_correct_decision.json",
    resume_from_checkpoint: str = None,
    # ablation
    pair_mode: str = "wrong_only",  # "short_only" | "wrong_only" | "both"
    # wandb config
    wandb_project: str = "my-recommandation-project",
    wandb_name: str = "dpo_ablation_qwen2.5_7b_wrong_reasoning_correct_decision",
    # training hyperparameters
    beta: float = 0.1,
    batch_size: int = 1,
    num_train_epochs: int = 4,
    learning_rate: float = 1e-6,
    warmup_ratio: float = 0.25,
    cutoff_len: int = 2048,
    eval_step=0.05,
    gradient_accumulation_steps: int = 8,
):
    """
    DPO ablation training.

    pair_mode:
      - short_only: (chosen=long_cot, rejected=short_cot)
      - wrong_only: (chosen=long_cot, rejected=wrong_long_cot)
      - both: use both kinds of pairs (same as original dpo.py behavior)
    """

    os.environ["WANDB_PROJECT"] = wandb_project

    if pair_mode not in {"short_only", "wrong_only", "both"}:
        raise ValueError("pair_mode must be one of: short_only, wrong_only, both")

    # Avoid overwriting results across ablations
    if not os.path.normpath(output_dir).endswith(os.path.normpath(pair_mode)):
        output_dir = os.path.join(output_dir, pair_mode)
    if not os.path.normpath(logging_dir).endswith(os.path.normpath(pair_mode)):
        logging_dir = os.path.join(logging_dir, pair_mode)

    def build_instruction(history, candidates):
        instruction = (
            "Based on the user's purchase history, recommend the most suitable item from the candidates.\n\n"
        )
        if history:
            instruction += "User's Purchase History:\n"
            for idx, item in enumerate(history, 1):
                instruction += f"{idx}. {item}\n"
            instruction += "\n"

        instruction += "Candidate Items:\n"
        for key, value in sorted(candidates.items(), key=lambda x: int(x[0])):
            instruction += f"{key}. {value}\n"
        instruction += "\nPlease provide a detailed reasoning process and recommend the most suitable item."
        return instruction

    def build_long_cot(long_cot_reasoning):
        if not long_cot_reasoning:
            return ""

        def safe_key(k):
            try:
                return (0, int(k))
            except Exception:
                return (1, str(k))

        cot_text = ""
        for key in sorted(long_cot_reasoning.keys(), key=safe_key):
            cot_text += f"{long_cot_reasoning[key]}\n\n"
        return cot_text.strip()

    def build_short_cot(short_cot_reasoning):
        if not short_cot_reasoning:
            return ""

        def safe_key(k):
            try:
                return (0, int(k))
            except Exception:
                return (1, str(k))

        cot_text = ""
        for key in sorted(short_cot_reasoning.keys(), key=safe_key):
            cot_text += f"{short_cot_reasoning[key]}\n\n"
        return cot_text.strip()

    def format_dpo_data(instruction, cot_data, recommendation):
        if cot_data:
            response_text = f"{cot_data}\n\nFinal Recommendation: {recommendation}"
        else:
            response_text = f"Final Recommendation: {recommendation}"

        prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
        completion = f"{response_text}<|im_end|>"
        return prompt, completion

    def load_json_data(file_path):
        print(f"Loading dataset from {file_path}...")
        with open(file_path, "r", encoding="utf-8") as f:
            data_dict = json.load(f)
        return list(data_dict.values())

    long_cot_data = load_json_data(long_cot_dataset)
    short_cot_data = load_json_data(short_cot_dataset)
    rejected_data = load_json_data(rejected_dataset)

    print(f"Loaded {len(long_cot_data)} long CoT samples")
    print(f"Loaded {len(short_cot_data)} short CoT samples")
    print(f"Loaded {len(rejected_data)} rejected samples")

    def create_key(data_point):
        history_str = "::".join(data_point.get("history", []))
        candidates_str = "::".join(
            sorted([f"{k}:{v}" for k, v in data_point.get("candidates", {}).items()])
        )
        return f"{history_str}||{candidates_str}"

    # index short cot by key for fast lookup
    short_by_key = {}
    for item in short_cot_data:
        short_by_key[create_key(item)] = item

    # index rejected list by key
    rejected_dict = {}
    for item in rejected_data:
        key = create_key(item)
        rejected_dict.setdefault(key, []).append(item)

    dpo_data = []

    for long_item in long_cot_data:
        history = long_item.get("history", [])
        candidates = long_item.get("candidates", {})
        long_cot_reasoning = long_item.get("long_cot_reasoning", {})
        recommendation = long_item.get(
            "recommendation_decision", long_item.get("answer", "")
        )

        instruction = build_instruction(history, candidates)
        long_cot = build_long_cot(long_cot_reasoning)
        prompt, chosen_completion = format_dpo_data(instruction, long_cot, recommendation)

        key = create_key(long_item)

        # (chosen=long, rejected=short)
        if pair_mode in {"short_only", "both"}:
            matched_short = short_by_key.get(key)
            if matched_short is not None:
                short_cot_reasoning = matched_short.get("short_cot_reasoning", {})
                short_recommendation = matched_short.get(
                    "recommendation_decision", matched_short.get("answer", "")
                )
                short_cot = build_short_cot(short_cot_reasoning)
                _, rejected1_completion = format_dpo_data(
                    instruction, short_cot, short_recommendation
                )
                dpo_data.append(
                    {
                        "prompt": prompt,
                        "chosen": chosen_completion,
                        "rejected": rejected1_completion,
                        "chosen_text": f"{prompt}{chosen_completion}",
                        "rejected_text": f"{prompt}{rejected1_completion}",
                        "reject_type": "short_cot",
                    }
                )

        # (chosen=long, rejected=wrong_long)
        if pair_mode in {"wrong_only", "both"}:
            matched_rejected_list = rejected_dict.get(key, [])
            if matched_rejected_list:
                matched_rejected = random.choice(matched_rejected_list)
                # 不把 still 格式的数据当作 rejected 用（避免污染训练）
                # `train_long_cot_gt_still_rejected.json` 通常包含 status/final_recommendation/attempts 等字段。
                if "status" in matched_rejected:
                    wrong_rec = ""
                else:
                    # 兼容不同 rejected 数据格式：
                    # - 有些版本包含 original_recommendation（仍未订正的 wrong label）
                    # - 也可能只有 long_cot_reasoning + recommendation_decision（推荐错误项）
                    wrong_rec = (
                        matched_rejected.get("original_recommendation")
                        or matched_rejected.get("recommendation_decision")
                        or matched_rejected.get("final_recommendation")
                        or ""
                    )

                if wrong_rec:
                    wrong_long_cot_reasoning = matched_rejected.get("long_cot_reasoning", {})
                    wrong_long_cot = build_long_cot(wrong_long_cot_reasoning)

                    if wrong_long_cot:
                        _, rejected2_completion = format_dpo_data(instruction, wrong_long_cot, wrong_rec)
                    else:
                        error_cot = (
                            "After analyzing the user's purchase history and candidate items, "
                            f"I recommend {wrong_rec}."
                        )
                        _, rejected2_completion = format_dpo_data(instruction, error_cot, wrong_rec)

                    dpo_data.append(
                        {
                            "prompt": prompt,
                            "chosen": chosen_completion,
                            "rejected": rejected2_completion,
                            "chosen_text": f"{prompt}{chosen_completion}",
                            "rejected_text": f"{prompt}{rejected2_completion}",
                            "reject_type": "wrong_long_cot",
                        }
                    )

    print(f"Generated {len(dpo_data)} DPO training samples (pair_mode={pair_mode})")

    random.shuffle(dpo_data)
    split_idx = int(len(dpo_data) * 0.9)
    train_list = dpo_data[:split_idx]
    val_list = dpo_data[split_idx:]

    print(f"Train samples: {len(train_list)}, Val samples: {len(val_list)}")

    train_dataset = Dataset.from_list(train_list)
    val_dataset = Dataset.from_list(val_list)

    # save formatted data
    formatted_data_dir = os.path.join(output_dir, f"formatted_data_{pair_mode}")
    os.makedirs(formatted_data_dir, exist_ok=True)
    train_json_path = os.path.join(formatted_data_dir, "train_dpo_formatted.json")
    val_json_path = os.path.join(formatted_data_dir, "val_dpo_formatted.json")

    print(f"\nSaving formatted training data to {train_json_path}...")
    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(train_list, f, ensure_ascii=False, indent=2)

    print(f"Saving formatted validation data to {val_json_path}...")
    with open(val_json_path, "w", encoding="utf-8") as f:
        json.dump(val_list, f, ensure_ascii=False, indent=2)

    print("Formatted data saved successfully!\n")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    device_map = "auto"

    def check_model_path(path):
        if os.path.isabs(path):
            abs_path = path
        else:
            abs_path = os.path.abspath(path)
        if os.path.exists(abs_path) and os.path.isdir(abs_path):
            adapter_config = os.path.join(abs_path, "adapter_config.json")
            config_file = os.path.join(abs_path, "config.json")
            if os.path.exists(adapter_config) or os.path.exists(config_file):
                return abs_path, True
        return None, False

    sft_path, sft_exists = check_model_path(sft_model_path)
    base_path, base_exists = check_model_path(base_model_name)

    if base_exists:
        base_model_path = base_path
        base_local_files_only = True
        print(f"Found base model at: {base_model_path}")
    else:
        base_model_path = base_model_name
        base_local_files_only = False
        print(f"Warning: Base model not found locally. Using: {base_model_name}")

    if sft_exists:
        print(f"Found SFT adapter at: {sft_path}")
        print("Will load base model and then SFT adapter...")
        use_sft_model = True
    else:
        print(f"Warning: SFT model not found at: {sft_model_path}")
        print("Will load base model only (SFT adapter not found)...")
        use_sft_model = False

    load_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
        "quantization_config": bnb_config,
        "torch_dtype": torch.bfloat16,
    }
    if base_local_files_only:
        load_kwargs["local_files_only"] = True

    print(f"Loading base model from {base_model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)

    if use_sft_model:
        print(f"Loading SFT LoRA adapter from {sft_path}...")
        base_model = PeftModel.from_pretrained(base_model, sft_path, is_trainable=True)
        print("SFT model loaded successfully!")
    elif resume_from_checkpoint:
        print(f"Resuming DPO training from {resume_from_checkpoint}...")
        base_model = PeftModel.from_pretrained(
            base_model, resume_from_checkpoint, is_trainable=True
        )
    else:
        print("Warning: Creating new LoRA adapter. This should not happen if SFT model exists.")
        peft_config = LoraConfig(
            inference_mode=False,
            r=32,
            lora_alpha=8,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.1,
            task_type="CAUSAL_LM",
        )
        base_model = get_peft_model(base_model, peft_config)

    base_model.print_trainable_parameters()

    print(f"Loading reference model from {base_model_path}...")
    model_ref = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)

    if use_sft_model:
        reference_model = PeftModel.from_pretrained(model_ref, sft_path, is_trainable=False)
        print("Reference model loaded from SFT model (frozen).")
    elif resume_from_checkpoint:
        reference_model = PeftModel.from_pretrained(
            model_ref, resume_from_checkpoint, is_trainable=False
        )
    else:
        reference_model = model_ref

    tokenizer_path = base_path if base_exists else base_model_name
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, trust_remote_code=True, local_files_only=base_local_files_only
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logging_dir, exist_ok=True)

    if isinstance(eval_step, float) and eval_step < 1.0:
        total_steps = (
            len(train_dataset)
            // (batch_size * gradient_accumulation_steps)
            * num_train_epochs
        )
        eval_steps = max(1, int(total_steps * eval_step))
        save_steps = eval_steps
    else:
        eval_steps = int(eval_step)
        save_steps = eval_steps

    training_args = DPOConfig(
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        bf16=True,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=100,
        load_best_model_at_end=False,
        eval_strategy="no",
        logging_steps=1,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        report_to="wandb" if wandb_project else None,
        run_name=wandb_name if wandb_name else None,
        logging_dir=logging_dir,
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        ddp_find_unused_parameters=False,
        max_length=cutoff_len,
        max_prompt_length=cutoff_len,
    )

    dpo_trainer = DPOTrainer(
        base_model,
        reference_model,
        args=training_args,
        beta=beta,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )

    dpo_trainer.train()
    dpo_trainer.save_model(output_dir)

    final_dir = os.path.join(output_dir, "final_checkpoint")
    dpo_trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)


if __name__ == "__main__":
    fire.Fire(train)

