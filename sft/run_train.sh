#!/bin/bash
# 使用torchrun进行多卡分布式训练

# 设置GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 获取GPU数量
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}')

echo "=========================================="
echo "  使用torchrun启动多卡训练"
echo "=========================================="
echo "GPU设置: ${CUDA_VISIBLE_DEVICES}"
echo "GPU数量: ${NUM_GPUS}"
echo "配置文件: config.json"
echo "=========================================="

# 使用torchrun启动训练
torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --master_port=29500 \
    train_torchrun.py \
    config.json

echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo ""
echo "查看训练结果:"
echo "  模型: ls -lh /data_16tb_01/yinxuexiong/model/qwen3-4b-math-sft/"
echo "  TensorBoard: tensorboard --logdir=logs --port=6006"
echo ""
