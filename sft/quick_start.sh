#!/bin/bash
# 快速开始脚本 - 一键完成所有准备工作

set -e  # 遇到错误立即退出

echo "=========================================="
echo "  Qwen3-8B 数学微调 - 快速开始"
echo "=========================================="
echo ""

# 工作目录
cd /home/yinxuexiong/math/sft

# 步骤1: 环境检查
echo "步骤 1/3: 检查环境..."
echo "------------------------------------------"
python3 check_env.py
if [ $? -ne 0 ]; then
    echo ""
    echo "✗ 环境检查失败，请先解决上述问题"
    exit 1
fi
echo ""

# 步骤2: 准备数据
echo "步骤 2/3: 准备训练数据..."
echo "------------------------------------------"
if [ -f "data/train_data.jsonl" ]; then
    echo "训练数据已存在，跳过数据准备"
    echo "如需重新准备，请删除 data/ 目录后重试"
else
    bash run_prepare_data.sh
    if [ $? -ne 0 ]; then
        echo "✗ 数据准备失败"
        exit 1
    fi
fi
echo ""

# 步骤3: 启动TensorBoard
echo "步骤 3/3: 启动TensorBoard..."
echo "------------------------------------------"
if pgrep -f "tensorboard.*6006" > /dev/null; then
    echo "TensorBoard已在运行，跳过启动"
else
    bash start_tensorboard.sh
fi
echo ""

# 完成
echo "=========================================="
echo "  ✓ 准备工作已完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "  1. 检查GPU配置："
echo "     nano run_train.sh"
echo "     (修改 CUDA_VISIBLE_DEVICES 为你的GPU编号)"
echo ""
echo "  2. 启动训练："
echo "     bash run_train.sh"
echo "     或后台运行："
echo "     nohup bash run_train.sh > training.log 2>&1 &"
echo ""
echo "  3. 监控训练："
echo "     - TensorBoard: http://localhost:6006"
echo "     - 监控脚本: bash monitor_training.sh"
echo "     - 查看日志: tail -f output/trainer_log.txt"
echo ""
echo "=========================================="


