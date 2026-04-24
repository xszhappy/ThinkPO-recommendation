import os
import torch
import re
import wandb
import random
import json
import fire
import numpy as np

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
        
        # 对文本进行 tokenization
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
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
                # 如果找不到，将整个序列的 labels 设置为 ignore_index（这种情况不应该发生）
                labels[i, :] = self.ignore_index
        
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
    eval_step = 0.2,  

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
        for key in sorted(long_cot_reasoning.keys(), key=lambda x: int(x)):
            cot_text += f"{long_cot_reasoning[key]}\n\n"
        
        return cot_text.strip()
    
    def process_data(data_point):
        """处理单个数据点，转换为训练格式"""
        # 从JSON格式中提取数据
        history = data_point.get("history", [])
        candidates = data_point.get("candidates", {})
        long_cot_reasoning = data_point.get("long_cot_reasoning", {})
        recommendation_decision = data_point.get("recommendation_decision", data_point.get("answer", ""))
        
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
        # <|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{long_cot}<|im_end|>
        prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
        completion = f"{long_cot}<|im_end|>"
        
        # 组合为训练文本（SFTTrainer 需要 text 字段）
        text = f"{prompt}{completion}"
        
        return {
            "text": text,
            "prompt": prompt,  # 保留用于 data collator
            "completion": completion  # 保留用于 data collator
        }
    
    # 加载JSON数据
    print(f"Loading dataset from {dataset}...")
    with open(dataset, 'r', encoding='utf-8') as f:
        data_dict = json.load(f)
    
    # 转换为列表格式
    data_list = []
    for key, value in data_dict.items():
        data_list.append(value)
    
    # 划分训练集和验证集 (90% train, 10% val)
    random.shuffle(data_list)
    split_idx = int(len(data_list) * 0.9)
    train_list = data_list[:split_idx]
    val_list = data_list[split_idx:]
    
    print(f"Train samples: {len(train_list)}, Val samples: {len(val_list)}")
    
    # 创建数据集
    train_dataset = Dataset.from_list(train_list)
    val_dataset = Dataset.from_list(val_list)
    
    # 处理数据
    train_data = train_dataset.shuffle(seed=42).map(process_data)
    train_data = train_data.remove_columns(train_dataset.column_names)
    
    val_data = val_dataset.shuffle(seed=42).map(process_data)
    val_data = val_data.remove_columns(val_dataset.column_names)
    
    print("Sample training data:")
    print(train_data[0])
    
    # 保存转换后的数据为 JSON 文件
    formatted_data_dir = os.path.join(output_dir, "formatted_data")
    os.makedirs(formatted_data_dir, exist_ok=True)
    
    # 转换为列表格式并保存
    train_formatted = [{"text": item["text"], "prompt": item["prompt"], "completion": item["completion"]} for item in train_data]
    val_formatted = [{"text": item["text"], "prompt": item["prompt"], "completion": item["completion"]} for item in val_data]
    
    train_json_path = os.path.join(formatted_data_dir, "train_formatted.json")
    val_json_path = os.path.join(formatted_data_dir, "val_formatted.json")
    
    print(f"\nSaving formatted training data to {train_json_path}...")
    with open(train_json_path, 'w', encoding='utf-8') as f:
        json.dump(train_formatted, f, ensure_ascii=False, indent=2)
    
    print(f"Saving formatted validation data to {val_json_path}...")
    with open(val_json_path, 'w', encoding='utf-8') as f:
        json.dump(val_formatted, f, ensure_ascii=False, indent=2)
    
    print(f"Formatted data saved successfully! Train: {len(train_formatted)} samples, Val: {len(val_formatted)} samples\n")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    device_index = Accelerator().process_index
    device_map = {"": device_index}

    # 检查模型路径是否为本地路径
    # 尝试多个可能的路径位置
    possible_paths = []
    
    if os.path.isabs(model_name):
        # 如果是绝对路径，直接使用
        possible_paths.append(model_name)
    else:
        # 尝试相对于当前工作目录
        possible_paths.append(os.path.abspath(model_name))
        # 尝试相对于脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths.append(os.path.join(script_dir, model_name))
        # 尝试相对于脚本所在目录的父目录（项目根目录）
        possible_paths.append(os.path.join(os.path.dirname(script_dir), model_name))
        # 尝试相对路径 ../model_name
        possible_paths.append(os.path.join(script_dir, "..", model_name))
        possible_paths.append(os.path.abspath(os.path.join(script_dir, "..", model_name)))
    
    # 查找第一个存在的路径
    model_path = None
    local_files_only = False
    
    print(f"Checking for local model with name: {model_name}")
    for path in possible_paths:
        normalized_path = os.path.normpath(path)
        abs_path = os.path.abspath(normalized_path)
        print(f"  Checking: {abs_path}")
        if os.path.exists(abs_path) and os.path.isdir(abs_path):
            # 检查是否包含模型文件（config.json）
            config_file = os.path.join(abs_path, "config.json")
            if os.path.exists(config_file):
                model_path = abs_path  # 使用绝对路径
                local_files_only = True
                print(f"✓ Found local model at: {model_path}")
                print(f"  Config file exists: {config_file}")
                print(f"  Using local_files_only=True")
                break
    
    if model_path is None:
        # 如果找不到本地路径，检查是否是有效的 HuggingFace repo ID
        # HuggingFace repo ID 不应该包含路径分隔符（除了 namespace/repo 格式）
        if os.sep in model_name or '/' in model_name or '\\' in model_name:
            # 如果包含路径分隔符但不是有效的本地路径，报错
            print(f"Error: Model path '{model_name}' not found locally and contains path separators.")
            print(f"Checked paths:")
            for path in possible_paths:
                print(f"  - {os.path.abspath(os.path.normpath(path))}")
            raise FileNotFoundError(
                f"Model not found at any of the checked paths. "
                f"Please ensure the model directory exists and contains config.json"
            )
        # 如果是模型名称，可能需要从 HuggingFace 下载
        model_path = model_name
        local_files_only = False
        print(f"Warning: Local model not found. Using model name: {model_name}")
        print(f"This may attempt to download from HuggingFace if not cached.")
    
    # 使用 AutoModelForCausalLM 加载 Qwen2.5 模型
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map=device_map,
        quantization_config=bnb_config,
        trust_remote_code=True,
        local_files_only=local_files_only
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)

    # 使用 AutoTokenizer 加载 Qwen2.5 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        local_files_only=local_files_only
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Qwen2.5 模型的 LoRA 配置
    # Qwen2 使用 q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    peft_config = LoraConfig(
        inference_mode=False,
        r=8,
        lora_alpha=32,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
    )

    base_model = get_peft_model(base_model, peft_config)
    
    # 确保模型关联 tokenizer（某些版本的 SFTTrainer 需要）
    if hasattr(base_model, 'set_tokenizer'):
        base_model.set_tokenizer(tokenizer)
    elif not hasattr(base_model, 'tokenizer'):
        base_model.tokenizer = tokenizer
    
    # 使用 assistant 标签作为响应模板
    response_template = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
        ignore_index=-100,
        max_length=cutoff_len
    )

    # ---------------- Metrics: 计算 token 级准确率 ----------------
    def compute_metrics(eval_preds):
        """
        计算简单的 token-level 准确率（忽略 label == -100 的位置）
        eval_preds: (predictions, label_ids)，均为 numpy 数组
        """
        preds, labels = eval_preds

        # preds 可能是 (logits, ...) 的 tuple，取第一个
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        preds = torch.from_numpy(preds)
        labels = torch.from_numpy(labels)

        # 取每个位置的 argmax 作为预测 token id
        pred_ids = preds.argmax(dim=-1)

        # 忽略 label 为 -100 的位置
        mask = labels != -100
        if mask.sum() == 0:
            return {"token_accuracy": 0.0}

        correct = (pred_ids == labels) & mask
        accuracy = correct.sum().item() / mask.sum().item()

        return {"token_accuracy": float(accuracy)}

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logging_dir, exist_ok=True)
    
    # 处理 eval_step：如果是浮点数，转换为步数
    if isinstance(eval_step, float) and eval_step < 1.0:
        # 如果是比例，计算实际步数
        total_steps = len(train_data) // (batch_size * gradient_accumulation_steps) * num_train_epochs
        eval_steps = max(1, int(total_steps * eval_step))
        save_steps = eval_steps
    else:
        eval_steps = int(eval_step)
        save_steps = eval_steps

    training_args = TrainingArguments(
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
        load_best_model_at_end=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        logging_steps=1,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        report_to="wandb" if wandb_project else None,
        run_name=wandb_name if wandb_name else None,
        logging_dir=logging_dir,
        gradient_checkpointing_kwargs={'use_reentrant': True}, 
        save_only_model=True,
        ddp_find_unused_parameters=False,  # should set to False because there are no unused parameters in the forward process
    )

    # TRL 新版 SFTTrainer 需要显式指定文本字段（或提供 formatting_func）
    # 我们在 process_data() 中已生成 "text" 字段，因此这里指定 dataset_text_field="text"
    trainer = SFTTrainer(
        model=base_model,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collator,
        dataset_text_field="text",
        compute_metrics=compute_metrics,
        max_seq_length=cutoff_len,
        args=training_args,
    )

    trainer.train() 
    trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)
