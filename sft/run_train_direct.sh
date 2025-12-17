#!/bin/bash
# 直接从Parquet训练 - 无需预处理，节省磁盘空间

# 设置环境变量 - 必须在启动DeepSpeed之前设置
export CUDA_VISIBLE_DEVICES=4,5,6,7  # 根据实际GPU数量调整
export PYTHONPATH="${PYTHONPATH}:/home/yinxuexiong/math/sft"

# 重要：确保CUDA设备按照用户指定的顺序
# DeepSpeed会自动检测CUDA_VISIBLE_DEVICES中的GPU数量
echo "原始GPU设置: ${CUDA_VISIBLE_DEVICES}"

# 获取GPU数量
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}')
echo "检测到 ${NUM_GPUS} 个GPU"
echo "GPU编号: ${CUDA_VISIBLE_DEVICES}"

# 设置主节点信息
MASTER_ADDR=localhost
MASTER_PORT=29500

echo "=========================================="
echo "开始多卡训练（直接读取Parquet）..."
echo "GPU设备: ${CUDA_VISIBLE_DEVICES}"
echo "配置文件: training_config_direct.json"
echo "DeepSpeed配置: ds_config.json"
echo "=========================================="
echo ""
echo "💡 优势："
echo "  ✓ 无需预处理数据"
echo "  ✓ 节省20-30GB磁盘空间"
echo "  ✓ 直接从Parquet加载数据"
echo "  ✓ 训练时动态采样数据"
echo ""
echo "=========================================="

# 使用deepspeed启动训练
# 注意：--num_gpus参数会让DeepSpeed使用指定数量的GPU
# DeepSpeed会使用CUDA_VISIBLE_DEVICES中前NUM_GPUS个可见的GPU
deepspeed --num_gpus=${NUM_GPUS} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train_direct.py \
    training_config_direct.json

echo "=========================================="
echo "训练启动完成！"
echo "=========================================="
echo ""
echo "监控训练进度："
echo "  TensorBoard: tensorboard --logdir=/home/yinxuexiong/math/sft/logs"
echo "  训练监控: bash monitor_training.sh"
echo "  模型保存: /data_16tb_01/yinxuexiong/model/qwen3-8b-math-sft/"
echo ""

