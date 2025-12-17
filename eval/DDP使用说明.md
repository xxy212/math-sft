# DDP评估系统使用说明

## 🎯 系统说明

本系统**仅使用DistributedDataParallel (DDP)** 进行多卡评估，性能更优，GPU负载均衡。

## 🚀 快速开始

### 基本用法

```bash
# 使用所有GPU (默认GPU 0,1,2,3)
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh

# 指定GPU
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0,1,2,3

# 只使用GPU 0和1
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0,1

# 只使用GPU 0
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0
```

## 📊 当前配置

- **模型路径**: `/home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B`
- **默认GPU**: `0,1,2,3`
- **数据集**: GSM8K, MATH, IneqMath
- **批次大小**: 8
- **并行方式**: DistributedDataParallel (DDP)

## 🔧 修复的问题

### DDP设备问题已修复

**问题**: 
```
ValueError: DistributedDataParallel device_ids and output_device arguments 
only work with single-device/multiple-device GPU modules or CPU modules, 
but got device_ids [1], output_device 1, and module parameters {device(type='cpu')}.
```

**原因**: 在DDP模式下，模型被加载到CPU但没有移动到GPU

**解决方案**: 修改了 `model_inference.py`
- DDP模式下先加载模型到CPU
- 然后显式移动到对应的GPU: `model.to(f'cuda:{rank}')`
- 再用DDP包装模型

## 🎮 使用示例

### 场景1: 完整评估 (推荐)

```bash
# 使用4张GPU进行完整评估
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0,1,2,3
```

### 场景2: 部分GPU

```bash
# GPU 0被占用，使用GPU 1,2,3
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 1,2,3

# 只使用GPU 0和1
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0,1
```

### 场景3: 单GPU测试

```bash
# 使用单个GPU
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0
```

### 场景4: 快速测试 (少量样本)

```bash
cd /home/yinxuexiong/math/eval

# 只评估10个样本
torchrun --nproc_per_node=1 run_eval.py \
    --model_path /home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B \
    --datasets gsm8k \
    --max_samples 10 \
    --batch_size 2 \
    --use_multi_gpu \
    --use_ddp
```

## 📈 预期输出

```
工作目录: /home/yinxuexiong/math/eval

=========================================
使用 DistributedDataParallel 进行评估
模型路径: /home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B
指定GPU: 0,1,2,3
GPU数量: 4
=========================================

从 .../Qwen3-8B 加载模型...
DDP模式: 加载模型到GPU 0
使用DistributedDataParallel, Local Rank: 0
DDP模式: 加载模型到GPU 1
使用DistributedDataParallel, Local Rank: 1
...

================================================================================
开始评估模型: .../Qwen3-8B
输出目录: /home/yinxuexiong/math/eval/results/Qwen3-8B_20231212_123456
评估数据集: gsm8k, math, ineqmath
使用多GPU: True
可用GPU数量: 4
================================================================================
```

## 💡 DDP的优势

相比其他方法:

✅ **性能更优**: 通信效率更高
✅ **GPU负载均衡**: 每个GPU负载相同
✅ **扩展性好**: 支持多机多卡
✅ **内存效率**: 每个GPU独立梯度

## ⚙️ 调整参数

### 修改批次大小

编辑 `run_eval_ddp.sh`:
```bash
--batch_size 8  # 改为你需要的值
```

### 修改模型路径

编辑 `run_eval_ddp.sh`:
```bash
MODEL_PATH=/path/to/your/model
```

### 修改默认GPU

编辑 `run_eval_ddp.sh`:
```bash
GPU_IDS=${1:-"0,1"}  # 改为你的默认GPU
```

### 修改端口 (如果29500被占用)

编辑 `run_eval_ddp.sh`:
```bash
--master_port=29500  # 改为其他端口，如29501
```

## 🐛 故障排查

### 问题1: 端口被占用

```
ERROR: Address already in use
```

**解决**: 修改端口
```bash
# 在run_eval_ddp.sh中修改
--master_port=29501  # 或其他端口
```

### 问题2: GPU内存不足

```
CUDA out of memory
```

**解决**: 减小batch_size
```bash
--batch_size 4  # 或更小
```

### 问题3: 进程卡住

**解决**: 
```bash
# 检查进程
ps aux | grep run_eval

# 杀死进程
pkill -f run_eval

# 重新运行
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh 0,1,2,3
```

## 📊 查看GPU状态

```bash
# 查看GPU使用情况
nvidia-smi

# 实时监控
watch -n 1 nvidia-smi

# 查看特定GPU
nvidia-smi -i 0,1,2,3
```

## 📁 查看结果

```bash
# 查看结果目录
ls -lh /home/yinxuexiong/math/eval/results/

# 查看最新结果
ls -lt /home/yinxuexiong/math/eval/results/ | head

# 查看汇总结果
cat /home/yinxuexiong/math/eval/results/<最新目录>/summary.json
```

## 🎓 技术细节

### DDP工作原理

1. **模型复制**: 每个GPU都有完整的模型副本
2. **数据分片**: 每个GPU处理不同的数据
3. **前向传播**: 独立进行
4. **梯度同步**: All-reduce操作同步梯度
5. **参数更新**: 同步更新

### 与DataParallel对比

| 特性 | DDP | DataParallel |
|------|-----|--------------|
| 性能 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| GPU负载 | 均衡 | GPU 0负载高 |
| 多机支持 | ✅ | ❌ |
| 通信效率 | 高 | 低 |
| 使用复杂度 | 中 | 低 |

## 📝 注意事项

1. ✅ DDP需要使用 `torchrun` 或 `torch.distributed.launch` 启动
2. ✅ 每个进程只能看到一个GPU
3. ✅ 数据会自动分配到不同GPU
4. ✅ 输出信息可能会重复显示（每个rank一份）
5. ✅ 使用脚本运行可以避免大部分问题

## 🎉 开始评估

```bash
# 立即开始
bash /home/yinxuexiong/math/eval/run_eval_ddp.sh
```

---

**系统版本**: v2.0.0 (DDP专用版)
**最后更新**: 2023-12-12
**推理方式**: DistributedDataParallel


