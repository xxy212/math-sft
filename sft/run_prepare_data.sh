#!/bin/bash
# 数据准备脚本

echo "=========================================="
echo "开始准备训练数据..."
echo "=========================================="

python prepare_data.py \
    --dataset_path /home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1 \
    --output_dir /home/yinxuexiong/math/sft/data \
    --sample_ratio 0.3 \
    --subset 4plus \
    --seed 42 \
    --max_length 2048

echo "=========================================="
echo "数据准备完成！"
echo "=========================================="


