#!/usr/bin/env python3
"""
数据预处理脚本：从Nemotron-CC-Math-v1数据集中随机抽取30%数据作为训练集
"""

import os
import json
import random
import argparse
from pathlib import Path
import pandas as pd
from tqdm import tqdm

def prepare_dataset(
    dataset_path: str,
    output_dir: str,
    sample_ratio: float = 0.3,
    subset: str = "4plus",
    seed: int = 42,
    max_length: int = 2048
):
    """
    从Nemotron-CC-Math数据集中随机抽取样本
    
    Args:
        dataset_path: 数据集根目录
        output_dir: 输出目录
        sample_ratio: 采样比例（默认30%）
        subset: 使用哪个子集 (3, 4plus, 4plus_MIND)
        seed: 随机种子
        max_length: 最大文本长度（过滤超长文本）
    """
    random.seed(seed)
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有parquet文件
    subset_path = Path(dataset_path) / subset
    parquet_files = sorted(list(subset_path.glob("*.parquet")))
    
    print(f"找到 {len(parquet_files)} 个parquet文件")
    print(f"将从 '{subset}' 子集中抽取 {sample_ratio*100}% 的数据")
    
    all_samples = []
    total_samples = 0
    
    # 读取所有数据
    print("\n读取数据文件...")
    for parquet_file in tqdm(parquet_files):
        df = pd.read_parquet(parquet_file)
        for _, row in df.iterrows():
            text = row['text']
            # 过滤空文本和超长文本
            if text and len(text.split()) <= max_length:
                all_samples.append({
                    'id': row['id'],
                    'text': text,
                    'metadata': row['metadata']
                })
        total_samples += len(df)
    
    print(f"\n总样本数: {total_samples}")
    print(f"过滤后样本数: {len(all_samples)}")
    
    # 随机采样
    random.shuffle(all_samples)
    sample_size = int(len(all_samples) * sample_ratio)
    selected_samples = all_samples[:sample_size]
    
    print(f"\n抽取样本数: {len(selected_samples)}")
    
    # 转换为训练格式（instruction format）
    train_samples = []
    for sample in selected_samples:
        # 将数学内容转换为instruction-response格式
        train_samples.append({
            "instruction": "请阅读并理解以下数学内容，并能够回答相关问题。",
            "input": "",
            "output": sample['text'],
            "id": sample['id']
        })
    
    # 保存为jsonl格式（用于训练）
    train_file = output_path / "train_data.jsonl"
    with open(train_file, 'w', encoding='utf-8') as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"\n训练数据已保存到: {train_file}")
    
    # 保存元数据统计信息
    stats = {
        "total_samples": total_samples,
        "filtered_samples": len(all_samples),
        "selected_samples": len(selected_samples),
        "sample_ratio": sample_ratio,
        "subset": subset,
        "seed": seed,
        "max_length": max_length,
        "output_file": str(train_file)
    }
    
    stats_file = output_path / "data_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"统计信息已保存到: {stats_file}")
    print("\n数据预处理完成！")
    
    return train_file, stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="准备Nemotron-CC-Math训练数据")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="/home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1",
        help="数据集根目录路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/yinxuexiong/math/sft/data",
        help="输出目录路径"
    )
    parser.add_argument(
        "--sample_ratio",
        type=float,
        default=0.3,
        help="采样比例 (0-1)"
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="4plus",
        choices=["3", "4plus", "4plus_MIND"],
        help="使用的数据子集"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="最大文本长度（单词数）"
    )
    
    args = parser.parse_args()
    
    prepare_dataset(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        sample_ratio=args.sample_ratio,
        subset=args.subset,
        seed=args.seed,
        max_length=args.max_length
    )


