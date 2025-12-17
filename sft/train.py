#!/usr/bin/env python3
"""
多卡分布式训练脚本 - 使用DeepSpeed和TensorBoard
支持Qwen3-8B模型在数学数据集上进行SFT微调
"""

import os
import sys

# ⚠️ 重要：在导入任何CUDA相关库之前，先确保CUDA_VISIBLE_DEVICES正确设置
if 'CUDA_VISIBLE_DEVICES' in os.environ:
    cuda_devices = os.environ['CUDA_VISIBLE_DEVICES']
    print(f"[GPU设置] CUDA_VISIBLE_DEVICES = {cuda_devices}")
    print(f"[GPU设置] 可见GPU数量: {len(cuda_devices.split(','))}")
else:
    print("[警告] CUDA_VISIBLE_DEVICES 未设置!")

import json
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed
)
from transformers.trainer_callback import TrainerCallback
import numpy as np

# 配置日志
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """模型相关参数"""
    model_name_or_path: str = field(
        default="/home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B",
        metadata={"help": "模型路径"}
    )
    use_flash_attention_2: bool = field(
        default=False,
        metadata={"help": "是否使用Flash Attention 2"}
    )
    trust_remote_code: bool = field(
        default=True,
        metadata={"help": "是否信任远程代码"}
    )


@dataclass
class DataArguments:
    """数据相关参数"""
    data_path: str = field(
        default="/home/yinxuexiong/math/sft/data/train_data.jsonl",
        metadata={"help": "训练数据路径"}
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "最大序列长度"}
    )
    preprocessing_num_workers: int = field(
        default=8,
        metadata={"help": "数据预处理进程数"}
    )


@dataclass
class TrainingArgumentsCustom(TrainingArguments):
    """训练相关参数"""
    output_dir: str = field(
        default="/home/yinxuexiong/math/sft/output",
        metadata={"help": "输出目录"}
    )
    num_train_epochs: int = field(
        default=3,
        metadata={"help": "训练轮数"}
    )
    per_device_train_batch_size: int = field(
        default=2,
        metadata={"help": "每个设备的batch size"}
    )
    gradient_accumulation_steps: int = field(
        default=8,
        metadata={"help": "梯度累积步数"}
    )
    learning_rate: float = field(
        default=2e-5,
        metadata={"help": "学习率"}
    )
    warmup_ratio: float = field(
        default=0.1,
        metadata={"help": "warmup比例"}
    )
    lr_scheduler_type: str = field(
        default="cosine",
        metadata={"help": "学习率调度器类型"}
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "日志记录步数"}
    )
    save_steps: int = field(
        default=500,
        metadata={"help": "模型保存步数"}
    )
    save_total_limit: int = field(
        default=3,
        metadata={"help": "最多保存的checkpoint数量"}
    )
    fp16: bool = field(
        default=True,
        metadata={"help": "是否使用FP16混合精度训练"}
    )
    bf16: bool = field(
        default=False,
        metadata={"help": "是否使用BF16混合精度训练"}
    )
    deepspeed: Optional[str] = field(
        default="/home/yinxuexiong/math/sft/ds_config.json",
        metadata={"help": "DeepSpeed配置文件路径"}
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "是否使用梯度检查点以节省显存"}
    )
    optim: str = field(
        default="adamw_torch",
        metadata={"help": "优化器类型"}
    )
    report_to: List[str] = field(
        default_factory=lambda: ["tensorboard"],
        metadata={"help": "报告到哪些平台"}
    )
    logging_dir: Optional[str] = field(
        default="/home/yinxuexiong/math/sft/logs",
        metadata={"help": "TensorBoard日志目录"}
    )
    ddp_find_unused_parameters: bool = field(
        default=False,
        metadata={"help": "DDP是否查找未使用的参数"}
    )
    dataloader_num_workers: int = field(
        default=4,
        metadata={"help": "数据加载器的工作进程数"}
    )


def build_instruction_prompt(instruction: str, input_text: str = "") -> str:
    """构建指令提示"""
    if input_text:
        return f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
    else:
        return f"### 指令:\n{instruction}\n\n### 回答:\n"


def preprocess_function(examples, tokenizer, max_seq_length):
    """数据预处理函数"""
    model_inputs = {
        "input_ids": [],
        "attention_mask": [],
        "labels": []
    }
    
    for i in range(len(examples['instruction'])):
        instruction = examples['instruction'][i]
        input_text = examples['input'][i] if 'input' in examples else ""
        output = examples['output'][i]
        
        # 构建prompt
        prompt = build_instruction_prompt(instruction, input_text)
        full_text = prompt + output
        
        # Tokenize
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None
        )
        
        # 计算prompt的长度，用于标记labels
        prompt_tokenized = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None
        )
        prompt_length = len(prompt_tokenized["input_ids"])
        
        # 创建labels（prompt部分设为-100，不计算loss）
        labels = [-100] * prompt_length + tokenized["input_ids"][prompt_length:]
        
        model_inputs["input_ids"].append(tokenized["input_ids"])
        model_inputs["attention_mask"].append(tokenized["attention_mask"])
        model_inputs["labels"].append(labels)
    
    return model_inputs


def main():
    # 解析参数
    import sys
    from transformers import HfArgumentParser
    
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArgumentsCustom))
    
    # 查找命令行参数中的json配置文件
    json_file = None
    for arg in sys.argv[1:]:
        if arg.endswith(".json") and not arg.startswith("--"):
            json_file = arg
            break
    
    if json_file:
        # 从json文件加载参数
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(json_file)
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # 设置随机种子
    set_seed(training_args.seed)
    
    # 日志
    logger.info(f"Training/evaluation parameters {training_args}")
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Data parameters {data_args}")
    
    # 创建输出目录
    os.makedirs(training_args.output_dir, exist_ok=True)
    os.makedirs(training_args.logging_dir, exist_ok=True)
    
    # 加载tokenizer
    logger.info(f"Loading tokenizer from {model_args.model_name_or_path}")
    try:
        # 尝试使用fast tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
            use_fast=True,
            padding_side="right"
        )
    except Exception as e:
        logger.warning(f"Fast tokenizer failed: {e}")
        logger.info("Falling back to slow tokenizer")
        # 回退到slow tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
            use_fast=False,
            padding_side="right"
        )
    
    # 设置特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    logger.info(f"Loading model from {model_args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
        torch_dtype=torch.float16 if training_args.fp16 else torch.bfloat16 if training_args.bf16 else torch.float32,
        use_flash_attention_2=model_args.use_flash_attention_2,
        device_map=None  # 让Trainer处理设备分配
    )
    
    # 启用梯度检查点
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    
    # 加载数据集
    logger.info(f"Loading dataset from {data_args.data_path}")
    dataset = load_dataset('json', data_files=data_args.data_path, split='train')
    logger.info(f"Dataset size: {len(dataset)}")
    
    # 预处理数据
    logger.info("Preprocessing dataset...")
    processed_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, data_args.max_seq_length),
        batched=True,
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )
    
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        padding=True
    )
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # 开始训练
    logger.info("*** Starting training ***")
    train_result = trainer.train()
    
    # 保存模型
    logger.info("*** Saving model ***")
    trainer.save_model()
    trainer.save_state()
    
    # 保存训练指标
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    
    logger.info("*** Training completed ***")


if __name__ == "__main__":
    main()

