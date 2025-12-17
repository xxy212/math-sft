#!/usr/bin/env python3
"""
使用torchrun的分布式训练脚本 - 直接从Parquet训练
支持多卡DDP训练和TensorBoard
"""

import os
import sys

# 设置 HuggingFace datasets 缓存目录
# 使用软链接: /home/yinxuexiong/math/sft/hf_cache -> /data_16tb_01/yinxuexiong/math/huggingface_cache
script_dir = os.path.dirname(os.path.abspath(__file__))
cache_dir = os.path.join(script_dir, "hf_cache")
# 解析软链接获取真实路径
cache_dir_real = os.path.realpath(cache_dir)
os.makedirs(cache_dir_real, exist_ok=True)
os.environ['HF_DATASETS_CACHE'] = cache_dir_real
os.environ['HF_HOME'] = cache_dir_real
print(f"[缓存设置] HF_DATASETS_CACHE = {cache_dir_real}")

# 在导入CUDA相关库之前设置GPU
if 'CUDA_VISIBLE_DEVICES' in os.environ:
    cuda_devices = os.environ['CUDA_VISIBLE_DEVICES']
    print(f"[GPU设置] CUDA_VISIBLE_DEVICES = {cuda_devices}")
    print(f"[GPU设置] 可见GPU数量: {len(cuda_devices.split(','))}")

import json
import logging
from dataclasses import dataclass, field
from typing import Optional, List
import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed
)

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
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={"help": "注意力实现方式: None(默认), 'flash_attention_2', 'sdpa', 'eager'"}
    )
    trust_remote_code: bool = field(
        default=True,
        metadata={"help": "是否信任远程代码"}
    )


@dataclass
class DataArguments:
    """数据相关参数"""
    dataset_path: str = field(
        default="/home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1",
        metadata={"help": "数据集根路径"}
    )
    subset: str = field(
        default="4plus",
        metadata={"help": "数据子集 (3, 4plus, 4plus_MIND)"}
    )
    sample_ratio: float = field(
        default=0.3,
        metadata={"help": "随机采样比例"}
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
        default="/data_16tb_01/yinxuexiong/model/qwen3-8b-math-sft",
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
    dataloader_num_workers: int = field(
        default=4,
        metadata={"help": "数据加载器的工作进程数"}
    )
    ddp_find_unused_parameters: bool = field(
        default=False,
        metadata={"help": "DDP是否查找未使用的参数"}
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
    
    instruction = "请阅读并理解以下数学内容，并能够回答相关问题。"
    
    for i in range(len(examples['text'])):
        text = examples['text'][i]
        
        # 过滤空文本和超长文本
        if not text or len(text.split()) > max_seq_length * 2:
            continue
        
        # 构建prompt
        prompt = build_instruction_prompt(instruction, "")
        full_text = prompt + text
        
        # Tokenize
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None
        )
        
        # 计算prompt的长度
        prompt_tokenized = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None
        )
        prompt_length = len(prompt_tokenized["input_ids"])
        
        # 创建labels（prompt部分设为-100）
        labels = [-100] * prompt_length + tokenized["input_ids"][prompt_length:]
        
        model_inputs["input_ids"].append(tokenized["input_ids"])
        model_inputs["attention_mask"].append(tokenized["attention_mask"])
        model_inputs["labels"].append(labels)
    
    return model_inputs


def main():
    # 解析参数
    from transformers import HfArgumentParser
    
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArgumentsCustom))
    
    # 查找JSON配置文件
    json_file = None
    for arg in sys.argv[1:]:
        if arg.endswith(".json") and not arg.startswith("--"):
            json_file = arg
            break
    
    if json_file:
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(json_file)
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # 设置随机种子
    set_seed(training_args.seed)
    
    # 日志
    logger.info(f"Training parameters: {training_args}")
    logger.info(f"Model parameters: {model_args}")
    logger.info(f"Data parameters: {data_args}")
    
    # 创建输出目录
    os.makedirs(training_args.output_dir, exist_ok=True)
    os.makedirs(training_args.logging_dir, exist_ok=True)
    
    # 验证GPU设置
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        if local_rank == 0:  # 只在主进程打印
            logger.info(f"检测到 {num_gpus} 个可用GPU")
            for i in range(num_gpus):
                gpu_name = torch.cuda.get_device_properties(i).name
                logger.info(f"  GPU {i}: {gpu_name}")
    
    # 加载tokenizer
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"Loading tokenizer from {model_args.model_name_or_path}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
            use_fast=True,
            padding_side="right"
        )
    except Exception as e:
        logger.warning(f"Fast tokenizer failed: {e}, falling back to slow tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
            use_fast=False,
            padding_side="right"
        )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"Loading model from {model_args.model_name_or_path}")
    
    # 准备模型加载参数
    model_kwargs = {
        "trust_remote_code": model_args.trust_remote_code,
        "torch_dtype": torch.float16 if training_args.fp16 else torch.bfloat16 if training_args.bf16 else torch.float32,
    }
    
    # 只在指定了attn_implementation时才添加该参数
    if model_args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = model_args.attn_implementation
    
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs
    )
    
    # 启用梯度检查点
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    
    # 加载数据集（只在主进程打印）
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"Loading dataset from {data_args.dataset_path}/{data_args.subset}")
    
    import glob
    parquet_pattern = f"{data_args.dataset_path}/{data_args.subset}/*.parquet"
    parquet_files = sorted(glob.glob(parquet_pattern))
    
    if not parquet_files:
        raise ValueError(f"No parquet files found at {parquet_pattern}")
    
    # 如果需要采样,使用 split 参数直接加载指定比例的数据
    if data_args.sample_ratio < 1.0:
        # 将比例转换为百分比字符串
        percent = int(data_args.sample_ratio * 100)
        if percent < 1:
            percent = 1  # 至少加载1%
        
        split_str = f"train[:{percent}%]"
        
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            logger.info(f"Loading {percent}% of dataset using split='{split_str}'")
        
        dataset = load_dataset(
            'parquet',
            data_files={'train': parquet_files},
            split=split_str,
            streaming=False
        )
        
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            logger.info(f"Sampled dataset size: {len(dataset)} examples")
    else:
        # 加载完整数据集
        dataset = load_dataset(
            'parquet',
            data_files={'train': parquet_files},
            split='train',
            streaming=False
        )
        
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            logger.info(f"Loaded full dataset size: {len(dataset)} examples")
    
    # 预处理数据
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"Preprocessing dataset with {data_args.preprocessing_num_workers} workers...")
        logger.info(f"Dataset size before processing: {len(dataset)} examples")
    
    # 添加进度条的 tokenization
    from tqdm.auto import tqdm
    
    processed_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, data_args.max_seq_length),
        batched=True,
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
        load_from_cache_file=True,  # 使用缓存加速
        keep_in_memory=False  # 不全部加载到内存
    )
    
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(f"✅ Preprocessing completed!")
        logger.info(f"Processed dataset size: {len(processed_dataset)} examples")
    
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
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info("=" * 80)
        logger.info("*** Starting training ***")
        total_steps = len(processed_dataset) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * training_args.world_size)
        logger.info(f"📊 Training Configuration:")
        logger.info(f"  - Total training steps: ~{total_steps}")
        logger.info(f"  - Per device batch size: {training_args.per_device_train_batch_size}")
        logger.info(f"  - Gradient accumulation steps: {training_args.gradient_accumulation_steps}")
        logger.info(f"  - Number of GPUs: {training_args.world_size}")
        logger.info(f"  - Epochs: {training_args.num_train_epochs}")
        logger.info(f"  - Dataset size: {len(processed_dataset)} examples")
        logger.info(f"  - Logging every {training_args.logging_steps} steps")
        logger.info(f"  - Saving every {training_args.save_steps} steps")
        logger.info("=" * 80)
    
    train_result = trainer.train()
    
    # 保存模型
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info("=" * 80)
        logger.info("*** Saving model ***")
        trainer.save_model()
        trainer.save_state()
        
        # 保存训练指标
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        
        logger.info("✅ *** Training completed ***")
        logger.info("=" * 80)


if __name__ == "__main__":
    main()

