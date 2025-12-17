# 项目总结

## 📦 项目概述

本项目为 **Qwen3-8B** 模型在 **Nemotron-CC-Math-v1** 数学数据集上的监督微调（Supervised Fine-Tuning, SFT）训练环境。

### 核心特性

✅ **多卡训练支持** - 使用DeepSpeed ZeRO-3进行分布式训练
✅ **TensorBoard集成** - 完整的训练监控和可视化
✅ **自动化流程** - 从数据准备到模型训练的一键式脚本
✅ **显存优化** - CPU offload支持，可在较小显存GPU上训练大模型
✅ **完整文档** - 详细的使用指南和故障排除手册

## 📂 文件清单

### 核心脚本

| 文件名 | 描述 | 用途 |
|--------|------|------|
| `train.py` | 训练主脚本 | 执行模型训练 |
| `prepare_data.py` | 数据预处理脚本 | 从原始数据集抽取并格式化训练数据 |
| `test_model.py` | 模型测试脚本 | 测试训练好的模型 |

### 配置文件

| 文件名 | 描述 | 说明 |
|--------|------|------|
| `training_config.json` | 训练超参数配置 | 包含学习率、batch size等训练参数 |
| `ds_config.json` | DeepSpeed配置 | ZeRO-3优化策略配置 |
| `requirements.txt` | Python依赖 | 所有需要的Python包 |

### Shell脚本

| 文件名 | 描述 | 用途 |
|--------|------|------|
| `quick_start.sh` | 快速开始脚本 | 一键完成所有准备工作 |
| `run_prepare_data.sh` | 数据准备脚本 | 执行数据预处理 |
| `run_train.sh` | 训练启动脚本 | 启动多卡训练 |
| `monitor_training.sh` | 训练监控脚本 | 实时查看训练状态 |
| `start_tensorboard.sh` | TensorBoard启动脚本 | 启动TensorBoard服务 |

### 工具和文档

| 文件名 | 描述 |
|--------|------|
| `check_env.py` | 环境检查工具 |
| `README.md` | 项目说明文档 |
| `USAGE.md` | 详细使用指南 |
| `PROJECT_SUMMARY.md` | 本文件 - 项目总结 |
| `.gitignore` | Git忽略规则 |

## 🎯 快速使用流程

### 方式1: 一键启动（推荐）

```bash
cd /home/yinxuexiong/math/sft
bash quick_start.sh
# 然后根据提示修改GPU配置并启动训练
bash run_train.sh
```

### 方式2: 分步执行

```bash
# 1. 检查环境
python3 check_env.py

# 2. 准备数据（抽取30%数据）
bash run_prepare_data.sh

# 3. 启动TensorBoard
bash start_tensorboard.sh

# 4. 启动训练
bash run_train.sh

# 5. 监控训练（另一个终端）
bash monitor_training.sh
```

## ⚙️ 技术架构

### 训练框架

```
Qwen3-8B (基础模型)
    ↓
Transformers (训练框架)
    ↓
DeepSpeed ZeRO-3 (分布式优化)
    ↓
PyTorch FSDP (底层实现)
    ↓
多GPU并行训练
```

### DeepSpeed ZeRO-3 特点

- **参数分片**: 将8B参数分散到多个GPU
- **CPU Offload**: 将优化器状态offload到CPU以节省显存
- **梯度累积**: 支持大batch size训练
- **混合精度**: FP16自动混合精度训练

### 数据处理流程

```
原始数据 (Parquet格式)
    ↓
随机采样 (30%)
    ↓
格式转换 (Instruction-Response)
    ↓
Tokenization
    ↓
DataLoader
    ↓
训练
```

## 📊 训练配置详解

### 默认配置

```json
{
  "模型": "Qwen3-8B",
  "数据集": "Nemotron-CC-Math-v1 (4plus子集，30%采样)",
  "训练轮数": 3,
  "batch_size": "2 × 8梯度累积 × 4GPU = 64",
  "学习率": "2e-5 (cosine衰减)",
  "序列长度": 2048,
  "优化器": "AdamW",
  "混合精度": "FP16",
  "分布式策略": "DeepSpeed ZeRO-3"
}
```

### 显存需求

**使用ZeRO-3 + CPU Offload:**
- 每GPU显存: ~20-30GB
- 推荐配置: 4×RTX 3090 (24GB) 或更高

**使用ZeRO-2（更快，需要更多显存）:**
- 每GPU显存: ~40-50GB
- 推荐配置: 4×A100 (40/80GB)

## 📈 预期性能

### 训练时间（参考）

| GPU配置 | 数据量 | 单epoch时间 | 总时间(3 epochs) |
|---------|--------|-------------|-----------------|
| 4×A100 80GB | 30%数据 | 4-6小时 | 12-18小时 |
| 4×V100 32GB | 30%数据 | 8-12小时 | 24-36小时 |
| 4×RTX 3090 24GB | 30%数据 | 10-14小时 | 30-42小时 |

*注: 实际时间取决于数据集大小、网络速度等因素*

### Loss曲线参考

- **初始loss**: 2.5-3.5
- **训练过程**: 稳定下降
- **最终loss**: 1.0-1.5（取决于数据质量和训练轮数）

## 🔧 常见调优场景

### 场景1: 显存不足（OOM）

```json
// training_config.json
{
  "per_device_train_batch_size": 1,     // 从2降到1
  "gradient_accumulation_steps": 16,    // 从8增到16
  "max_seq_length": 1024               // 从2048降到1024
}
```

### 场景2: 追求更快速度

```json
// ds_config.json
{
  "zero_optimization": {
    "stage": 2,  // 从ZeRO-3改为ZeRO-2
    // 移除offload配置
  }
}

// training_config.json
{
  "use_flash_attention_2": true,  // 启用Flash Attention
  "dataloader_num_workers": 8     // 增加数据加载线程
}
```

### 场景3: 提升模型质量

```json
// training_config.json
{
  "num_train_epochs": 5,          // 增加训练轮数
  "learning_rate": 1e-5,          // 降低学习率
  "warmup_ratio": 0.05            // 减少warmup比例
}

// 并考虑使用更多训练数据
// prepare_data.py --sample_ratio 0.5  (50%数据)
```

## 📁 目录结构

```
/home/yinxuexiong/math/
├── math_datasets/
│   └── Nemotron-CC-Math-v1/     # 原始数据集
│       ├── 3/                    # 质量分数3的数据
│       ├── 4plus/                # 质量分数4-5的数据
│       └── 4plus_MIND/           # MIND方法处理的数据
├── model/
│   └── model/modelscope/hub/models/Qwen/
│       └── Qwen3-8B/            # 基础模型
└── sft/                         # 本项目目录
    ├── *.py                     # Python脚本
    ├── *.sh                     # Shell脚本
    ├── *.json                   # 配置文件
    ├── *.md                     # 文档
    ├── data/                    # 处理后的训练数据
    │   ├── train_data.jsonl
    │   └── data_stats.json
    ├── output/                  # 训练输出
    │   ├── checkpoint-*/
    │   └── pytorch_model.bin
    └── logs/                    # TensorBoard日志
        └── events.out.tfevents.*
```

## 🎓 学习资源

### DeepSpeed相关
- [DeepSpeed官方文档](https://www.deepspeed.ai/)
- [ZeRO论文](https://arxiv.org/abs/1910.02054)
- [DeepSpeed教程](https://www.deepspeed.ai/tutorials/)

### 模型和数据集
- [Qwen3技术报告](https://github.com/QwenLM/Qwen)
- [Nemotron-CC-Math论文](https://arxiv.org/abs/2508.15096)
- [Hugging Face Transformers文档](https://huggingface.co/docs/transformers/)

### 训练技巧
- [大模型训练最佳实践](https://huggingface.co/docs/transformers/perf_train_gpu_many)
- [混合精度训练指南](https://pytorch.org/docs/stable/amp.html)
- [分布式训练教程](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)

## 🐛 故障排除快查表

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| CUDA OOM | 显存不足 | 减小batch size、序列长度，启用梯度检查点 |
| 训练速度慢 | CPU offload开销大 | 使用ZeRO-2，关闭offload |
| Loss不下降 | 学习率太小 | 增大学习率到5e-5 |
| Loss震荡 | 学习率太大 | 减小学习率到1e-5 |
| DeepSpeed初始化失败 | 版本不兼容 | 重新安装deepspeed |
| 数据加载错误 | 数据格式问题 | 重新运行prepare_data.py |
| TensorBoard无数据 | 训练未开始或路径错误 | 检查logs目录，刷新浏览器 |

## ✅ 测试清单

在开始训练前，请确认：

- [ ] 环境检查通过 (`python3 check_env.py`)
- [ ] GPU可用且驱动正常 (`nvidia-smi`)
- [ ] 数据已准备 (`data/train_data.jsonl`存在)
- [ ] GPU配置已修改 (`run_train.sh`中的`CUDA_VISIBLE_DEVICES`)
- [ ] 磁盘空间充足（至少50GB可用）
- [ ] TensorBoard已启动（可选）

## 📞 支持

如遇到问题：

1. 查看 `USAGE.md` 中的故障排除部分
2. 运行 `python3 check_env.py` 检查环境
3. 查看训练日志: `tail -f output/trainer_log.txt`
4. 检查GPU状态: `nvidia-smi`

## 📝 更新日志

### v1.0 (2024-12-11)

- ✅ 初始版本发布
- ✅ 支持多卡训练（DeepSpeed）
- ✅ TensorBoard集成
- ✅ 完整文档和工具脚本
- ✅ 数据预处理管道
- ✅ 环境检查工具

---

**项目路径**: `/home/yinxuexiong/math/sft`  
**创建日期**: 2024-12-11  
**Python版本**: 3.8+  
**PyTorch版本**: 2.0+  
**推荐GPU**: NVIDIA A100, V100, RTX 3090或更高


