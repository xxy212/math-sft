#!/bin/bash
# 启动TensorBoard服务

LOG_DIR="/home/yinxuexiong/math/sft/logs"
PORT=6006

echo "=========================================="
echo "启动TensorBoard..."
echo "=========================================="
echo "日志目录: ${LOG_DIR}"
echo "端口: ${PORT}"
echo ""

# 检查端口是否被占用
if lsof -Pi :${PORT} -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "警告: 端口 ${PORT} 已被占用"
    echo "正在尝试关闭旧的TensorBoard进程..."
    pkill -f "tensorboard.*${PORT}"
    sleep 2
fi

# 启动TensorBoard
nohup tensorboard --logdir=${LOG_DIR} --port=${PORT} --bind_all > /home/yinxuexiong/math/sft/tensorboard.log 2>&1 &

sleep 2

if pgrep -f "tensorboard.*${PORT}" > /dev/null; then
    echo "✓ TensorBoard已成功启动！"
    echo ""
    echo "访问地址："
    echo "  本地: http://localhost:${PORT}"
    echo "  远程: http://$(hostname -I | awk '{print $1}'):${PORT}"
    echo ""
    echo "日志文件: /home/yinxuexiong/math/sft/tensorboard.log"
    echo ""
    echo "停止TensorBoard: pkill -f 'tensorboard.*${PORT}'"
else
    echo "✗ TensorBoard启动失败，请查看日志"
    cat /home/yinxuexiong/math/sft/tensorboard.log
fi

echo "=========================================="


