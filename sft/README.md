# Qwen3-8B 数学数据集微调 - Torchrun版本

使用torchrun进行多卡分布式训练，直接从Parquet数据集训练。

## 📁 项目结构

```
/home/yinxuexiong/math/sft/
├── train_torchrun.py      # 训练脚本
├── config.json            # 训练配置
├── run_train.sh           # 启动脚本
├── requirements.txt       # Python依赖
└── README.md              # 本文件
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置GPU

编辑 `run_train.sh`，设置你要使用的GPU：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7  # 根据实际情况修改
```

### 3. 调整训练参数（可选）

编辑 `config.json`：

```json
{
  "sample_ratio": 0.3,                    // 数据采样比例
  "num_train_epochs": 3,                   // 训练轮数
  "per_device_train_batch_size": 2,       // 每GPU的batch size
  "gradient_accumulation_steps": 8,        // 梯度累积
  "learning_rate": 2e-5,                  // 学习率
  "max_seq_length": 2048                  // 最大序列长度
}
```

### 4. 启动训练

```bash
cd /home/yinxuexiong/math/sft
bash run_train.sh
```

## 📊 监控训练

### TensorBoard

```bash
tensorboard --logdir=logs --port=6006
```

然后访问: http://localhost:6006

### GPU监控

```bash
watch -n 1 nvidia-smi
```

### 查看训练日志

训练日志会直接输出到终端。

## 💾 训练输出

模型和checkpoint保存在：

```
/data_16tb_01/yinxuexiong/model/qwen3-8b-math-sft/
├── checkpoint-500/
├── checkpoint-1000/
├── ...
└── pytorch_model.bin  # 最终模型
```

## ⚙️ 技术细节

- **分布式框架**: PyTorch DDP (Distributed Data Parallel)
- **启动器**: torchrun
- **数据格式**: 直接读取Parquet文件
- **混合精度**: FP16
- **梯度检查点**: 启用（节省显存）

## 🔧 常见问题

### 显存不足

减小配置中的这些参数：

```json
{
  "per_device_train_batch_size": 1,       // 从2降到1
  "gradient_accumulation_steps": 16,      // 从8增到16
  "max_seq_length": 1024                  // 从2048降到1024
}
```

### 修改GPU数量

编辑 `run_train.sh`：

```bash
# 使用4个GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 使用所有GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

### 修改数据采样比例

编辑 `config.json`：

```json
{
  "sample_ratio": 0.5  // 使用50%数据
}
```

## 📝 配置说明

### 核心参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| sample_ratio | 数据采样比例 | 0.3 (30%) |
| num_train_epochs | 训练轮数 | 3 |
| per_device_train_batch_size | 每GPU的batch | 2 |
| gradient_accumulation_steps | 梯度累积 | 8 |
| learning_rate | 学习率 | 2e-5 |

### 有效Batch Size

```
总batch size = per_device_train_batch_size × 
                gradient_accumulation_steps × 
                GPU数量

例如: 2 × 8 × 7 = 112
```

## 🎓 数据集

- **来源**: Nemotron-CC-Math-v1 (NVIDIA)
- **子集**: 4plus (高质量数学内容)
- **格式**: Parquet文件
- **位置**: /home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1/4plus/

## 📦 模型

- **基础模型**: Qwen3-8B
- **位置**: /home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B/
- **参数量**: 8B

## 🔄 训练流程

1. 从Parquet文件加载数据
2. 随机采样指定比例的数据
3. Tokenization（CPU多进程）
4. 多GPU分布式训练（torchrun + DDP）
5. 定期保存checkpoint
6. TensorBoard实时监控

## 📧 问题反馈

遇到问题请检查：
1. GPU是否可用：`nvidia-smi`
2. Python依赖是否安装：`pip list | grep torch`
3. 数据集路径是否正确
4. 显存是否充足
