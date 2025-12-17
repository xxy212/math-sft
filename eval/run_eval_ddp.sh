#!/bin/bash

# 使用torch.distributed.launch进行多卡评估的脚本
# 用法: bash run_eval_ddp.sh [gpu_ids]
# 示例: bash run_eval_ddp.sh 0,1,2,3  (使用GPU 0,1,2,3)
#      bash run_eval_ddp.sh 0,1      (只使用GPU 0,1)
#      bash run_eval_ddp.sh         (使用所有GPU)

# 获取脚本所在目录并切换到该目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "工作目录: $SCRIPT_DIR"
echo ""

MODEL_PATH=/home/yinxuexiong/math/model/model/qwen3-4b-math-sft
GPU_IDS=${1:-"0,1,2,3,4,5,6,7"}  # 第一个参数是GPU ID

# 如果指定了GPU
if [ -n "$GPU_IDS" ]; then
    export CUDA_VISIBLE_DEVICES=$GPU_IDS
    # 计算GPU数量
    NUM_GPUS=$(echo $GPU_IDS | tr ',' '\n' | wc -l)
    echo "========================================="
    echo "使用 DistributedDataParallel 进行评估"
    echo "模型路径: $MODEL_PATH"
    echo "指定GPU: $GPU_IDS"
    echo "GPU数量: $NUM_GPUS"
    echo "========================================="
else
    NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
    echo "========================================="
    echo "使用 DistributedDataParallel 进行评估"
    echo "模型路径: $MODEL_PATH"
    echo "使用所有可用GPU"
    echo "GPU数量: $NUM_GPUS"
    echo "========================================="
fi

# 使用torchrun (推荐) 或 python -m torch.distributed.launch    
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29300 \
    run_eval.py \
    --model_path "$MODEL_PATH" \
    --datasets  ineqmath gsm8k math\
    --batch_size 48 \
    --use_multi_gpu \
    --use_ddp \
    --save_intermediate

echo ""
echo "评估完成!"

