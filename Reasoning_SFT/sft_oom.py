import os
import torch
import re
import wandb
import random
import json
import fire
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from datasets import Dataset
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from accelerate import Accelerator


class DataCollatorForCompletionOnlyLM:
    """自定义数据整理器，只对 completion 部分计算损失"""
    def __init__(self, response_template, tokenizer, ignore_index=-100, max_length=2048):
        self.response_template = response_template  # token ids list
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.max_length = max_length
    
    def __call__(self, features):
        # features 可能是原始文本或已 tokenized 的数据
        # 首先检查格式并提取文本
        texts = []
        for feature in features:
            if "text" in feature:
                texts.append(feature["text"])
            elif "input_ids" in feature:
                # 如果已经是 tokenized，需要先解码
                if isinstance(feature["input_ids"], list):
                    texts.append(self.tokenizer.decode(feature["input_ids"], skip_special_tokens=False))
                else:
                    texts.append(self.tokenizer.decode(feature["input_ids"], skip_special_tokens=False))
            else:
                # 尝试组合 prompt 和 completion
                prompt = feature.get("prompt", "")
                completion = feature.get("completion", "")
                texts.append(prompt + completion)
        
        # 对文本进行 tokenization - 优化：明确截断/填充策略
        batch = self.tokenizer(
            texts,
            padding="longest",  # 明确填充策略
            truncation=True,
            truncation_side="right",  # 右侧截断（符合生成任务习惯）
            max_length=self.max_length,
            return_tensors="pt",
            return_attention_mask=True,  # 显式返回attention_mask
        )
        
        # 找到 response_template 的位置
        labels = batch["input_ids"].clone()
        response_template_tensor = torch.tensor(self.response_template, dtype=labels.dtype)
        
        for i, input_ids in enumerate(batch["input_ids"]):
            response_start_idx = None
            
            # 在 input_ids 中查找 response_template
            for j in range(len(input_ids) - len(self.response_template) + 1):
                if torch.equal(input_ids[j:j+len(self.response_template)], response_template_tensor):
                    response_start_idx = j + len(self.response_template)
                    break
            
            if response_start_idx is None:
                # 如果找不到，尝试查找 "<|im_start|>assistant\n" 的位置
                assistant_token = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
                assistant_token_tensor = torch.tensor(assistant_token, dtype=labels.dtype)
                for j in range(len(input_ids) - len(assistant_token) + 1):
                    if torch.equal(input_ids[j:j+len(assistant_token)], assistant_token_tensor):
                        response_start_idx = j + len(assistant_token)
                        break
            
            if response_start_idx is not None:
                # 将 prompt 部分的 labels 设置为 ignore_index
                labels[i, :response_start_idx] = self.ignore_index
            else:
                # 如果找不到，仅警告，不置为全忽略
                print(f"Warning: Response template not found in sample {i}, loss will be calculated for full sequence")
        
        batch["labels"] = labels
        return batch


random.seed(1958)
def train(
    # path
    output_dir="../models/sft_qwen2.5_7b",
    logging_dir="../models/sft_qwen2.5_7b/logs",
    model_name="../models/Qwen2.5-7B-Instruct",  # 相对于脚本目录的路径
    dataset="../Long_CoT_Generate/train_long_cot_gt.json",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    # wandb config
    wandb_project: str = "my-recommandation-project",
    wandb_name: str = "sft_qwen2.5_7b",   # the name of the wandb run (avoid same as output_dir)
    # training hyperparameters
    gradient_accumulation_steps: int = 16,
    batch_size: int = 1,
    num_train_epochs: int = 5,
    learning_rate: float = 2e-5,
    cutoff_len: int = 2048,  # Increased for long CoT
    eval_step = 0.05,
    lora_r: int = 16,  # 新增：可配置LoRA秩
    lora_alpha: int = 16,  # 新增：可配置LoRA缩放系数
):
    os.environ['WANDB_PROJECT'] = wandb_project
    
    def safe_key(k):
        """健壮的key排序函数：数字按数值排，非数字按字符串排"""
        try:
            return (0, int(k))
        except (ValueError, TypeError):
            return (1, str(k))
    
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
        for key, value in sorted(candidates.items(), key=lambda x: safe_key(x[0])):
            instruction += f"{key}. {value}\n"
        instruction += "\nPlease provide a detailed reasoning process and recommend the most suitable item."
        
        return instruction
    
    def build_long_cot(long_cot_reasoning):
        """将长CoT推理转换为文本格式（鲁棒版）"""
        if not long_cot_reasoning:
            return ""
        
        cot_text = ""
        # 优化：使用safe_key避免key非数字时报错
        for key in sorted(long_cot_reasoning.keys(), key=safe_key):
            cot_text += f"{long_cot_reasoning[key]}\n\n"
        
        return cot_text.strip()

    def process_data(data_point):
        """处理单个数据点，转换为训练格式"""
        try:
            # 从JSON格式中提取数据（加默认值，避免KeyError）
            history = data_point.get("history", []) or []
            candidates = data_point.get("candidates", {}) or {}
            long_cot_reasoning = data_point.get("long_cot_reasoning", {}) or {}
            recommendation_decision = data_point.get("recommendation_decision", data_point.get("answer", "")) or ""
            
            # 构建指令
            instruction = build_instruction(history, candidates)
            
            # 构建长CoT数据
            long_cot = build_long_cot(long_cot_reasoning)
            
            # 追加最终推荐
            if long_cot:
                long_cot += f"\n\nFinal Recommendation: {recommendation_decision}"
            else:
                long_cot = f"Final Recommendation: {recommendation_decision}"
            
            # 使用 Qwen2.5-Instruct 的 ChatML 格式
            prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
            completion = f"{long_cot}<|im_end|>"
            
            # 组合为训练文本（SFTTrainer 需要 text 字段）
            text = f"{prompt}{completion}"
            
            return {
                "text": text,
                "prompt": prompt,
                "completion": completion
            }
        except Exception as e:
            print(f"Warning: Failed to process data point {data_point.get('id', 'unknown')}: {e}")
            return None  # 过滤异常数据
    
    # 加载JSON数据（加异常处理）
    print(f"Loading dataset from {dataset}...")
    try:
        with open(dataset, 'r', encoding='utf-8') as f:
            data_dict = json.load(f)
    except UnicodeDecodeError:
        # 兼容 GBK 编码 JSON 文件
        with open(dataset, 'r', encoding='gbk') as f:
            data_dict = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {e}") from e
    
    # 转换为列表格式并过滤空值
    data_list = []
    for key, value in data_dict.items():
        if value:  # 过滤空数据
            data_list.append(value)
    
    if not data_list:
        raise ValueError("No valid data found in dataset!")
    
    # 划分训练集和验证集 (90% train, 10% val)
    random.shuffle(data_list)
    split_idx = max(1, int(len(data_list) * 0.9))  # 确保验证集至少1个样本
    train_list = data_list[:split_idx]
    val_list = data_list[split_idx:]
    
    print(f"Train samples: {len(train_list)}, Val samples: {len(val_list)}")
    
    # 创建数据集
    train_dataset = Dataset.from_list(train_list)
    val_dataset = Dataset.from_list(val_list)
    
    # 优化：先map再shuffle，效率更高；过滤异常数据
    train_data = train_dataset.map(process_data).filter(lambda x: x is not None)
    train_data = train_data.shuffle(seed=42)
    train_data = train_data.remove_columns(train_dataset.column_names)
    
    val_data = val_dataset.map(process_data).filter(lambda x: x is not None)
    val_data = val_data.shuffle(seed=42)
    val_data = val_data.remove_columns(val_dataset.column_names)
    
    if len(train_data) == 0:
        raise ValueError("No valid training data after processing!")
    
    print("Sample training data:")
    print(train_data[0]["text"][:500] + "..." if len(train_data[0]["text"]) > 500 else train_data[0]["text"])

    # 保存转换后的数据为 JSON 文件（加异常处理）
    formatted_data_dir = Path(output_dir) / "formatted_data"
    formatted_data_dir.mkdir(parents=True, exist_ok=True)

    # 转换为列表格式并保存
    train_formatted = [{"text": item["text"], "prompt": item["prompt"], "completion": item["completion"]} for item in train_data]
    val_formatted = [{"text": item["text"], "prompt": item["prompt"], "completion": item["completion"]} for item in val_data]
    
    try:
        train_json_path = formatted_data_dir / "train_formatted.json"
        with open(train_json_path, 'w', encoding='utf-8') as f:
            json.dump(train_formatted, f, ensure_ascii=False, indent=2)
        
        val_json_path = formatted_data_dir / "val_formatted.json"
        with open(val_json_path, 'w', encoding='utf-8') as f:
            json.dump(val_formatted, f, ensure_ascii=False, indent=2)
        
        print(f"Formatted data saved successfully! Train: {len(train_formatted)} samples, Val: {len(val_formatted)} samples\n")
    except Exception as e:
        print(f"Warning: Failed to save formatted data: {e}")

    # 优化：开启双重量化，进一步省显存
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,  # 新增：开启双重量化，省~0.5GB显存
    )

    device_index = Accelerator().process_index
    device_map = {"": device_index}

    # 路径检查逻辑（提取为函数，更简洁）
    def find_valid_model_path(model_name):
        """查找有效的模型路径"""
        possible_paths = []
        if os.path.isabs(model_name):
            possible_paths.append(model_name)
        else:
            script_dir = Path(__file__).absolute().parent
            possible_paths.extend([
                Path(model_name).absolute(),
                script_dir / model_name,
                script_dir.parent / model_name,
                script_dir / ".." / model_name,
            ])
        
        for path in possible_paths:
            path = path.resolve()
            if path.is_dir() and (path / "config.json").exists():
                return str(path), True
        return model_name, False
    
    model_path, local_files_only = find_valid_model_path(model_name)
    if local_files_only:
        print(f"✓ Found local model at: {model_path}")
    else:
        print(f"Warning: Local model not found. Using model name: {model_path}")

    # 加载模型（优化：加low_cpu_mem_usage，降低加载峰值显存）
    load_kwargs = {
        "device_map": device_map,
        "quantization_config": bnb_config,
        "trust_remote_code": True,
        "local_files_only": local_files_only,
        "low_cpu_mem_usage": True,  # 新增：降低模型加载时的显存峰值
        "torch_dtype": torch.bfloat16,
    }
    
    base_model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)

    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        local_files_only=local_files_only,
        padding_side="left",  # 显式指定padding侧
        truncation_side="right",  # 显式指定截断侧
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 显式设置bos/eos token（Qwen2.5需要）
    tokenizer.bos_token = "<|im_start|>" if "<|im_start|>" in tokenizer.vocab else tokenizer.bos_token
    tokenizer.eos_token = "<|im_end|>" if "<|im_end|>" in tokenizer.vocab else tokenizer.eos_token

    # LoRA配置优化：精简模块，调整r/alpha比例
    peft_config = LoraConfig(
        inference_mode=False,
        r=lora_r,  # 从8改为16，更适合7B模型
        lora_alpha=lora_alpha,  # 改为和r相等，缩放因子=1
        target_modules=['q_proj', 'v_proj'],  # 精简模块，减少训练参数
        lora_dropout=0.05,  # 从0.1降为0.05，减少过拟合
        task_type="CAUSAL_LM",
        bias="none",  # 新增：不训练bias，省显存
    )

    base_model = get_peft_model(base_model, peft_config)
    # 打印可训练参数，确认配置
    print("\nTrainable parameters:")
    base_model.print_trainable_parameters()

    # 关联tokenizer
    if hasattr(base_model, 'set_tokenizer'):
        base_model.set_tokenizer(tokenizer)
    elif not hasattr(base_model, 'tokenizer'):
        base_model.tokenizer = tokenizer
    
    # 初始化数据整理器
    response_template = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
        ignore_index=-100,
        max_length=cutoff_len
    )

    # 确保输出目录存在
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(logging_dir).mkdir(parents=True, exist_ok=True)
    
    # 处理eval_step
    if isinstance(eval_step, float) and eval_step < 1.0:
        total_steps = len(train_data) // (batch_size * gradient_accumulation_steps) * num_train_epochs
        eval_steps = max(1, int(total_steps * eval_step))
        save_steps = eval_steps
    else:
        eval_steps = int(eval_step)
        save_steps = eval_steps

    # 训练参数优化
    training_args = TrainingArguments(
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        num_train_epochs=num_train_epochs, 
        learning_rate=learning_rate,
        bf16=True,
        weight_decay=0.01,  # 新增：防止过拟合
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=100,
        load_best_model_at_end=False,
        eval_strategy="no",
        logging_steps=10,  # 从1改为10，减少日志开销
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        report_to="wandb" if wandb_project else None,
        run_name=wandb_name if wandb_name else None,
        logging_dir=logging_dir,
        gradient_checkpointing_kwargs={'use_reentrant': False},  # 新版参数，更省显存
        save_only_model=True,
        ddp_find_unused_parameters=False,
        remove_unused_columns=True,  # 新增：移除冗余列，省内存
    )

    # 初始化SFTTrainer
    trainer = SFTTrainer(
        model=base_model,
        train_dataset=train_data,
        eval_dataset=val_data if len(val_data) > 0 else None,  # 空验证集兼容
        data_collator=collator,
        dataset_text_field="text",
        max_seq_length=cutoff_len,
        args=training_args,
        packing=False,  # 显式关闭packing，避免序列拼接问题
    )

    # 开始训练
    try:
        if resume_from_checkpoint:
            print(f"\n[Resume] Resuming training from checkpoint: {resume_from_checkpoint}\n")
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
    finally:
        # 确保训练完成后保存模型
        print("\nSaving final model...")
        trainer.save_model(output_dir)
        
        final_checkpoint_dir = Path(output_dir) / "final_checkpoint"
        final_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(final_checkpoint_dir)
        tokenizer.save_pretrained(final_checkpoint_dir)
        print(f"Final model saved to: {final_checkpoint_dir}")
        
        # 关闭wandb，避免资源泄漏
        if wandb_project:
            wandb.finish()

if __name__ == "__main__":
    fire.Fire(train)