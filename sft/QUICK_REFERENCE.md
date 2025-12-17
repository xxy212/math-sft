# 快速参考卡片 🚀

## 🎯 一键启动

```bash
cd /home/yinxuexiong/math/sft
bash quick_start.sh
# 修改GPU配置后：
bash run_train.sh
```

## 📝 常用命令

### 数据准备
```bash
bash run_prepare_data.sh
```

### 环境检查
```bash
python3 check_env.py
```

### 启动训练
```bash
# 前台运行
bash run_train.sh

# 后台运行
nohup bash run_train.sh > training.log 2>&1 &
```

### 监控训练
```bash
# 使用监控脚本
bash monitor_training.sh

# TensorBoard
bash start_tensorboard.sh
# 访问: http://localhost:6006

# 查看日志
tail -f output/trainer_log.txt

# GPU状态
watch -n 1 nvidia-smi
```

### 测试模型
```bash
# 自动测试
python3 test_model.py --model_path output/

# 交互式测试
python3 test_model.py --model_path output/ --interactive
```

## ⚙️ 重要配置文件

### GPU配置
```bash
# 文件: run_train.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 修改为你的GPU编号
```

### 训练参数
```bash
# 文件: training_config.json
{
  "num_train_epochs": 3,              # 训练轮数
  "per_device_train_batch_size": 2,   # batch size
  "gradient_accumulation_steps": 8,    # 梯度累积
  "learning_rate": 2e-5,              # 学习率
  "max_seq_length": 2048              # 最大序列长度
}
```

### DeepSpeed配置
```bash
# 文件: ds_config.json
{
  "zero_optimization": {
    "stage": 3,  # ZeRO-3（显存优化）或 2（速度优化）
  }
}
```

## 🐛 快速故障排除

### CUDA Out of Memory
```json
// training_config.json - 减小显存使用
{
  "per_device_train_batch_size": 1,
  "gradient_accumulation_steps": 16,
  "max_seq_length": 1024
}
```

### 训练速度太慢
```json
// ds_config.json - 切换到ZeRO-2
{
  "zero_optimization": {
    "stage": 2  // 改为2
  }
}
// 删除或注释 offload_optimizer 和 offload_param
```

### 重新准备数据
```bash
rm -rf data/
bash run_prepare_data.sh
```

### 重启TensorBoard
```bash
pkill tensorboard
bash start_tensorboard.sh
```

## 📊 关键指标

### 显存需求
- **ZeRO-3 + Offload**: ~20-30GB/GPU
- **ZeRO-2**: ~40-50GB/GPU

### 训练时间（参考：30%数据）
- **4×A100 80GB**: ~12-18小时
- **4×V100 32GB**: ~24-36小时
- **4×RTX 3090**: ~30-42小时

### Loss参考值
- **初始**: 2.5-3.5
- **正常**: 稳定下降
- **结束**: 1.0-1.5

## 🔍 检查点

### 训练前检查
```bash
✓ python3 check_env.py  # 环境检查
✓ nvidia-smi            # GPU可用
✓ ls data/train_data.jsonl  # 数据已准备
✓ 修改 run_train.sh 中的 CUDA_VISIBLE_DEVICES
```

### 训练中监控
```bash
✓ TensorBoard: http://localhost:6006
✓ bash monitor_training.sh
✓ tail -f output/trainer_log.txt
```

### 训练后验证
```bash
✓ ls output/pytorch_model.bin  # 模型已保存
✓ python3 test_model.py --interactive  # 测试模型
```

## 📁 重要路径

```
模型:     /home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B
数据集:   /home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1
工作目录: /home/yinxuexiong/math/sft
训练数据: /home/yinxuexiong/math/sft/data/train_data.jsonl
输出:     /home/yinxuexiong/math/sft/output/
日志:     /home/yinxuexiong/math/sft/logs/
```

## 🆘 紧急问题

### 训练意外中断
```bash
# 会自动从最后的checkpoint恢复
bash run_train.sh
```

### 杀死训练进程
```bash
pkill -f train.py
```

### 清理输出文件
```bash
rm -rf output/* logs/*
```

### 查看进程
```bash
ps aux | grep train.py
```

## 📚 文档索引

- **快速开始**: 本文件
- **详细使用**: USAGE.md
- **项目说明**: README.md
- **完整总结**: PROJECT_SUMMARY.md

## 💡 提示

1. **首次使用**: 运行 `bash quick_start.sh`
2. **调试模式**: 设置较小的 `num_train_epochs=1` 进行测试
3. **保存checkpoints**: 每500步自动保存（可在 training_config.json 修改）
4. **分批训练**: 可以多次训练，会自动从上次断点继续

---

**快速获取帮助**: 查看对应的 `.md` 文档或运行检查脚本


