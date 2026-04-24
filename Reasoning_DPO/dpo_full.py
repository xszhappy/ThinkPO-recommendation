import os
import torch
import re
import random
import json

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import Dataset
from trl import DPOTrainer, DPOConfig

from accelerate import Accelerator
import fire

random.seed(1958)

def train(
    # path
    output_dir="../models/dpo_qwen2.5_7b",
    logging_dir="../models/dpo_qwen2.5_7b/logs",
    base_model_name="../models/Qwen2.5-7B-Instruct",  # 原始基础模型路径
    sft_model_path="../models/sft_qwen2.5_7b/final_checkpoint-282",  # SFT 训练后的模型路径
    long_cot_dataset="../Long_CoT_Generate/train_long_cot_gt.json",
    short_cot_dataset="../Short_CoT_Generate/train_short_cot_gt.json",
    rejected_dataset="../Long_CoT_Generate/train_long_cot_gt_rejected.json",
    resume_from_checkpoint: str = None,  # DPO training checkpoint (if resuming DPO training)
    # wandb config
    wandb_project: str = "my-recommandation-project",
    wandb_name: str = "dpo_qwen2.5_7b",   # the name of the wandb run
    # training hyperparameters
    beta: float = 0.06,   # 0.1 易过饱和，略降以延缓饱和、保留梯度
    batch_size: int = 1,
    num_train_epochs: int = 2,   # 4 epoch 易在后期无有效更新，改为 2，靠 eval 选 checkpoint
    learning_rate: float = 1e-6,
    warmup_ratio: float = 0.25,
    # cutoff_len=2048 为当前默认评估配置
    cutoff_len: int = 2048,
    eval_step = 0.05,
    gradient_accumulation_steps: int = 8,
):
    
    os.environ['WANDB_PROJECT'] = wandb_project

    def build_instruction(history, candidates):
        """构建推荐任务的指令"""
        instruction = "Based on the user's purchase history, recommend the most suitable item from the candidates.\n\n"
        
        # 添加历史记录
        if history:
            instruction += "User's Purchase History:\n"
            for idx, item in enumerate(history, 1):
                instruction += f"{idx}. {item}\n"
            instruction += "\n"
        
        # 添加候选物品
        instruction += "Candidate Items:\n"
        for key, value in sorted(candidates.items(), key=lambda x: int(x[0])):
            instruction += f"{key}. {value}\n"
        instruction += "\nPlease provide a detailed reasoning process and recommend the most suitable item."
        
        return instruction
    
    def build_long_cot(long_cot_reasoning):
        """将长CoT推理转换为文本格式"""
        if not long_cot_reasoning:
            return ""
        
        cot_text = ""
        # 键有可能不是纯数字，这里做健壮排序：数字在前按数值排，其它按字符串排
        def safe_key(k):
            try:
                return (0, int(k))
            except Exception:
                return (1, str(k))

        for key in sorted(long_cot_reasoning.keys(), key=safe_key):
            cot_text += f"{long_cot_reasoning[key]}\n\n"
        
        return cot_text.strip()
    
    def build_short_cot(short_cot_reasoning):
        """将短CoT推理转换为文本格式"""
        if not short_cot_reasoning:
            return ""
        
        cot_text = ""
        # 同样做健壮排序处理：数字在前按数值排，其它按字符串排
        def safe_key(k):
            try:
                return (0, int(k))
            except Exception:
                return (1, str(k))

        for key in sorted(short_cot_reasoning.keys(), key=safe_key):
            cot_text += f"{short_cot_reasoning[key]}\n\n"
        
        return cot_text.strip()
    
    def format_dpo_data(instruction, cot_data, recommendation):
        """格式化 DPO 数据：prompt 和 completion"""
        # 拼接 CoT 与推荐决策
        if cot_data:
            response_text = f"{cot_data}\n\nFinal Recommendation: {recommendation}"
        else:
            response_text = f"Final Recommendation: {recommendation}"
        
        # DPO 格式：
        # prompt: 只包含用户指令部分
        # chosen/rejected: 包含 assistant 响应
        prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
        completion = f"{response_text}<|im_end|>"
        
        return prompt, completion
    
    def load_json_data(file_path):
        """加载 JSON 数据文件"""
        print(f"Loading dataset from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            data_dict = json.load(f)
        
        # 转换为列表格式
        data_list = []
        for key, value in data_dict.items():
            data_list.append(value)
        
        return data_list
    
    # 加载三个数据源
    long_cot_data = load_json_data(long_cot_dataset)
    short_cot_data = load_json_data(short_cot_dataset)
    rejected_data = load_json_data(rejected_dataset)
    
    print(f"Loaded {len(long_cot_data)} long CoT samples")
    print(f"Loaded {len(short_cot_data)} short CoT samples")
    print(f"Loaded {len(rejected_data)} rejected samples")
    
    # 构建 DPO 数据
    # 训练用字段：prompt / chosen / rejected
    # 额外保存字段（用于查看 / 评估）：chosen_text / rejected_text（均为 <指令><CoT数据> 整体）
    dpo_data = []
    
    # 创建索引映射（基于 history 和 candidates 匹配）
    def create_key(data_point):
        """创建用于匹配的键"""
        history_str = "::".join(data_point.get("history", []))
        candidates_str = "::".join(sorted([f"{k}:{v}" for k, v in data_point.get("candidates", {}).items()]))
        return f"{history_str}||{candidates_str}"
    
    # 为 rejected 数据创建索引
    rejected_dict = {}
    for item in rejected_data:
        key = create_key(item)
        if key not in rejected_dict:
            rejected_dict[key] = []
        rejected_dict[key].append(item)
    
    # 处理长CoT数据（chosen）
    for long_item in long_cot_data:
        history = long_item.get("history", [])
        candidates = long_item.get("candidates", {})
        long_cot_reasoning = long_item.get("long_cot_reasoning", {})
        recommendation = long_item.get("recommendation_decision", long_item.get("answer", ""))
        
        # 构建指令
        instruction = build_instruction(history, candidates)
        
        # 构建长CoT数据
        long_cot = build_long_cot(long_cot_reasoning)
        
        # 格式化 chosen（长CoT）
        prompt, chosen_completion = format_dpo_data(instruction, long_cot, recommendation)
        
        # 查找匹配的短CoT数据（rejected1）
        key = create_key(long_item)
        matched_short = None
        for short_item in short_cot_data:
            if create_key(short_item) == key:
                matched_short = short_item
                break
        
        # 查找匹配的 rejected 数据（rejected2）
        matched_rejected = None
        if key in rejected_dict:
            # rejected_dict[key] 里有些条目是 still_rejected（通常包含 status 字段）。
            # 不能随机抽到 still_rejected 后直接丢掉 wrong_long：否则即便 wrong_long 存在也会被误跳过。
            # 因此先过滤掉含 status 的条目，再在剩余 wrong_long 中随机挑一个。
            candidate_wrongs = [r for r in rejected_dict[key] if "status" not in r]
            if candidate_wrongs:
                matched_rejected = random.choice(candidate_wrongs)
        
        # 构建 rejected1（短CoT）
        if matched_short:
            short_cot_reasoning = matched_short.get("short_cot_reasoning", {})
            short_recommendation = matched_short.get("recommendation_decision", matched_short.get("answer", ""))
            short_cot = build_short_cot(short_cot_reasoning)
            _, rejected1_completion = format_dpo_data(instruction, short_cot, short_recommendation)
            
            dpo_data.append({
                "prompt": prompt,
                "chosen": chosen_completion,
                "rejected": rejected1_completion,
                # 评估/查看用格式：<指令><CoT数据>
                "chosen_text": f"{prompt}{chosen_completion}",
                "rejected_text": f"{prompt}{rejected1_completion}",
                "reject_type": "short_cot",
            })
        
        # 构建 rejected2（错误长CoT）
        if matched_rejected:
            # 注意：不把 still 格式的数据当作 rejected 用
            # `train_long_cot_gt_still_rejected.json` 里通常包含 status/final_recommendation/attempts 等字段。
            # 这里已经在上一步过滤掉含 status 的条目，因此无需再次置空 matched_rejected。
            wrong_rec = (
                matched_rejected.get("original_recommendation")
                or matched_rejected.get("recommendation_decision")
                or matched_rejected.get("final_recommendation")
                or ""
            ) if matched_rejected else ""
            if matched_rejected and wrong_rec:
                wrong_long_cot_reasoning = matched_rejected.get("long_cot_reasoning", {})
                wrong_long_cot = build_long_cot(wrong_long_cot_reasoning)

                if wrong_long_cot:
                    _, rejected2_completion = format_dpo_data(instruction, wrong_long_cot, wrong_rec)
                else:
                    # fallback：没有可用 long_cot_reasoning 时，用简化错误推理
                    error_cot = (
                        "After analyzing the user's purchase history and candidate items, "
                        f"I recommend {wrong_rec}."
                    )
                    _, rejected2_completion = format_dpo_data(instruction, error_cot, wrong_rec)
                
                dpo_data.append({
                    "prompt": prompt,
                    "chosen": chosen_completion,
                    "rejected": rejected2_completion,
                    "chosen_text": f"{prompt}{chosen_completion}",
                    "rejected_text": f"{prompt}{rejected2_completion}",
                    "reject_type": "wrong_long_cot",
                })
    
    print(f"Generated {len(dpo_data)} DPO training samples")
    
    # 划分训练集和验证集 (90% train, 10% val)
    random.shuffle(dpo_data)
    split_idx = int(len(dpo_data) * 0.9)
    train_list = dpo_data[:split_idx]
    val_list = dpo_data[split_idx:]
    
    print(f"Train samples: {len(train_list)}, Val samples: {len(val_list)}")
    
    # 创建数据集
    train_dataset = Dataset.from_list(train_list)
    val_dataset = Dataset.from_list(val_list)
    
    # 保存格式化数据
    formatted_data_dir = os.path.join(output_dir, "formatted_data")
    os.makedirs(formatted_data_dir, exist_ok=True)
    
    train_json_path = os.path.join(formatted_data_dir, "train_dpo_formatted.json")
    val_json_path = os.path.join(formatted_data_dir, "val_dpo_formatted.json")
    
    print(f"\nSaving formatted training data to {train_json_path}...")
    with open(train_json_path, 'w', encoding='utf-8') as f:
        json.dump(train_list, f, ensure_ascii=False, indent=2)
    
    print(f"Saving formatted validation data to {val_json_path}...")
    with open(val_json_path, 'w', encoding='utf-8') as f:
        json.dump(val_list, f, ensure_ascii=False, indent=2)
    
    print(f"Formatted data saved successfully!\n")

    # 配置量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    # 使用 Hugging Face 的 device_map，将模型按层切分到可见 GPU
    # 注意：不要再手动用 Accelerator().process_index 绑定到单卡，否则第二块卡会闲置。
    device_map = "auto"

    # 检查 SFT 模型路径
    def check_model_path(path):
        """检查模型路径是否存在"""
        if os.path.isabs(path):
            abs_path = path
        else:
            abs_path = os.path.abspath(path)
        
        if os.path.exists(abs_path) and os.path.isdir(abs_path):
            # 检查是否是 PeftModel（有 adapter_config.json）或基础模型（有 config.json）
            adapter_config = os.path.join(abs_path, "adapter_config.json")
            config_file = os.path.join(abs_path, "config.json")
            if os.path.exists(adapter_config) or os.path.exists(config_file):
                return abs_path, True
        return None, False
    
    # 检查 SFT 模型和基础模型路径
    sft_path, sft_exists = check_model_path(sft_model_path)
    base_path, base_exists = check_model_path(base_model_name)
    
    # 确定基础模型路径（用于加载模型）
    if base_exists:
        base_model_path = base_path
        base_local_files_only = True
        print(f"Found base model at: {base_model_path}")
    else:
        base_model_path = base_model_name
        base_local_files_only = False
        print(f"Warning: Base model not found locally. Using: {base_model_name}")
    
    # 检查 SFT adapter 是否存在
    if sft_exists:
        print(f"Found SFT adapter at: {sft_path}")
        print("Will load base model and then SFT adapter...")
        use_sft_model = True
    else:
        print(f"Warning: SFT model not found at: {sft_model_path}")
        print("Will load base model only (SFT adapter not found)...")
        use_sft_model = False

    # 准备加载参数，统一使用 bfloat16 精度
    load_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
        "quantization_config": bnb_config,
        "torch_dtype": torch.bfloat16,
    }
    if base_local_files_only:
        load_kwargs["local_files_only"] = True
    
    # 首先从基础模型路径加载基础模型（不是从 SFT 路径）
    print(f"Loading base model from {base_model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)
    
    # 如果 SFT adapter 存在，加载它
    if use_sft_model:
        print(f"Loading SFT LoRA adapter from {sft_path}...")
        base_model = PeftModel.from_pretrained(base_model, sft_path, is_trainable=True)
        print("SFT model loaded successfully!")
    elif resume_from_checkpoint:
        # 如果恢复 DPO 训练
        print(f"Resuming DPO training from {resume_from_checkpoint}...")
        base_model = PeftModel.from_pretrained(base_model, resume_from_checkpoint, is_trainable=True)
    else:
        # 从基础模型创建新的 LoRA（这种情况不应该发生，因为应该从 SFT 开始）
        print("Warning: Creating new LoRA adapter. This should not happen if SFT model exists.")
        peft_config = LoraConfig(
        inference_mode=False,
        r=32,
        lora_alpha=8,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
        )
        base_model = get_peft_model(base_model, peft_config)

    base_model.print_trainable_parameters()

    # 加载参考模型（用于 DPO）- 应该和基础模型一样（都从 SFT 加载）
    print(f"Loading reference model from {base_model_path}...")
    model_ref = AutoModelForCausalLM.from_pretrained(base_model_path, **load_kwargs)
    
    if use_sft_model:
        # 参考模型也使用 SFT 的 adapter，但不训练
        reference_model = PeftModel.from_pretrained(model_ref, sft_path, is_trainable=False)
        print("Reference model loaded from SFT model (frozen).")
    elif resume_from_checkpoint:
        reference_model = PeftModel.from_pretrained(model_ref, resume_from_checkpoint, is_trainable=False)
    else: 
        reference_model = model_ref

    # 使用 AutoTokenizer 加载 Qwen2.5 tokenizer
    # tokenizer 应该从基础模型路径加载，而不是 SFT 路径
    tokenizer_path = base_path if base_exists else base_model_name
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, 
        trust_remote_code=True,
        local_files_only=base_local_files_only
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logging_dir, exist_ok=True)
    
    # 处理 eval_step：如果是浮点数，转换为步数（与 SFT 一致）
    if isinstance(eval_step, float) and eval_step < 1.0:
        total_steps = len(train_dataset) // (batch_size * gradient_accumulation_steps) * num_train_epochs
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
        # 关闭在线验证，只按步数保存 checkpoint，评估用独立脚本完成
        eval_strategy="no",
        load_best_model_at_end=False,
        logging_steps=1,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        report_to="wandb" if wandb_project else None,
        run_name=wandb_name if wandb_name else None,
        logging_dir=logging_dir,
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={'use_reentrant': True}, 
        ddp_find_unused_parameters=False,
        # DPO 特有配置：通过 Config 传入 max_length / max_prompt_length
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

    output_dir = os.path.join(output_dir, "final_checkpoint_1epoch_sft")
    dpo_trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)