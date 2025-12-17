# GPU设置和CPU进程数详解

## 🔍 两个容易混淆的概念

### 1. GPU数量 vs CPU进程数

```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7   ← 7个GPU（用于模型训练）
preprocessing_num_workers=8           ← 8个CPU进程（用于数据预处理）
```

**关键：这两个数字可以不同！**

## 📊 详细说明

### GPU数量（用于模型训练）

```bash
# Shell中设置
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7

# 作用：
- 控制哪些物理GPU对程序可见
- 影响模型训练的并行度
- 决定DeepSpeed使用多少张卡
```

**你的设置：7个GPU**（跳过物理GPU 6）

### CPU进程数（用于数据预处理）

```json
// training_config_direct.json
{
  "preprocessing_num_workers": 8  // CPU进程数
}
```

**作用：**
- 用于**数据加载和预处理**（tokenization）
- 在**CPU**上运行，不使用GPU
- 和GPU数量**完全独立**

**为什么显示 `num_proc=8`？**

```
Tokenizing dataset (num_proc=8):
                        ^^^^^^^
                        这是CPU进程数！
```

这8个进程在CPU上并行处理数据（tokenization），不会使用GPU。

## ❓ 为什么GPU 6还是被使用了？

### 可能的原因：

1. **旧进程残留**
   ```bash
   # 之前的训练进程还在运行
   ps aux | grep train_direct
   ```

2. **环境变量传递问题**
   - Shell设置了CUDA_VISIBLE_DEVICES
   - 但Python程序启动时可能被其他因素覆盖

3. **多个训练实例**
   - 有多个训练脚本同时运行
   - 其中一些可能用了不同的GPU设置

### 验证方法：

```bash
# 1. 检查当前运行的训练进程
ps aux | grep train_direct.py | grep -v grep

# 2. 检查每个进程的环境变量
ps aux | grep train_direct | awk '{print $2}' | \
    xargs -I {} cat /proc/{}/environ | tr '\0' '\n' | grep CUDA

# 3. 查看GPU使用情况
nvidia-smi
```

## ✅ 修复方案

### 1. 完全清理并重启（推荐）

```bash
# 停止所有训练进程
pkill -f train_direct
pkill -f deepspeed
sleep 5

# 验证清理
nvidia-smi

# 重新启动
cd /home/yinxuexiong/math/sft
bash run_train_direct.sh
```

### 2. 使用增强的训练脚本

新的 `train_direct.py` 已经添加了GPU验证：

```python
# 启动时立即打印GPU设置
[GPU设置] CUDA_VISIBLE_DEVICES = 0,1,2,3,4,5,7
[GPU设置] 可见GPU数量: 7

# 训练开始时验证
检测到 7 个可用GPU:
  GPU 0: NVIDIA A100 80GB PCIe
  GPU 1: NVIDIA A100 80GB PCIe
  ...
  GPU 6: NVIDIA A100 80GB PCIe (对应物理GPU 7)
```

如果看到不匹配的警告：
```
⚠️  GPU数量不匹配! CUDA_VISIBLE_DEVICES设置了7个，但PyTorch看到8个
```

说明环境变量没有正确传递。

## 🎯 正确的配置组合

### 示例1: 使用7个GPU（跳过GPU 6）

```bash
# run_train_direct.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7  # 7个GPU

# training_config_direct.json
{
  "preprocessing_num_workers": 8,  # CPU进程数（可以不同）
  "dataloader_num_workers": 4      # 数据加载线程数（每GPU）
}
```

**预期结果：**
- DeepSpeed使用7个GPU
- CPU上8个进程做数据预处理
- 显示：`num_proc=8` ✓（正常）

### 示例2: 使用所有8个GPU

```bash
# run_train_direct.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  # 8个GPU

# training_config_direct.json
{
  "preprocessing_num_workers": 16,  # 可以设置更多CPU进程
  "dataloader_num_workers": 4
}
```

## 📝 最佳实践

### CPU进程数设置建议

```python
# 建议值
preprocessing_num_workers = min(CPU核心数, 16)

# 查看CPU核心数
import multiprocessing
print(f"CPU核心数: {multiprocessing.cpu_count()}")
```

**经验值：**
- 小数据集：4-8个进程
- 大数据集：8-16个进程
- 超大数据集：16-32个进程

### GPU数量设置

```bash
# 根据可用GPU和任务需求设置
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 使用前4个GPU
export CUDA_VISIBLE_DEVICES=0,2,4,6  # 使用偶数编号GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7  # 跳过某个GPU
```

## 🔍 启动后验证checklist

启动训练后，应该看到：

```
[GPU设置] CUDA_VISIBLE_DEVICES = 0,1,2,3,4,5,7  ✓
[GPU设置] 可见GPU数量: 7  ✓
检测到 7 个可用GPU:  ✓
  GPU 0: NVIDIA A100 80GB PCIe  ✓
  ...
  GPU 6: NVIDIA A100 80GB PCIe  ✓ (物理GPU 7)
使用 8 个CPU进程进行数据预处理  ✓
Tokenizing dataset (num_proc=8):  ✓ (CPU进程，不是GPU)
```

然后在nvidia-smi中验证：

```bash
watch -n 1 nvidia-smi
```

应该看到：
- ✅ GPU 0,1,2,3,4,5,7 有你的训练进程
- ✅ GPU 6 没有你的训练进程（或只有其他进程）
- ✅ 每个GPU显存占用合理（20-40GB）

## ⚠️ 常见误区

### 误区1: "num_proc应该等于GPU数量"

**错误！** `num_proc` 是CPU进程数，和GPU无关。

### 误区2: "CUDA_VISIBLE_DEVICES设置了就一定生效"

**不一定！** Python代码如果在导入torch之前没有正确设置环境变量，可能会失效。

### 误区3: "GPU 6上有进程说明设置失败"

**不一定！** 可能是：
1. 旧进程残留
2. 其他用户/程序在使用
3. 多个训练实例并行

## 🚀 最终验证命令

```bash
# 完整验证流程
cd /home/yinxuexiong/math/sft

# 1. 清理
pkill -f train_direct
sleep 3

# 2. 检查GPU
nvidia-smi

# 3. 启动（会打印GPU信息）
bash run_train_direct.sh

# 4. 在另一个终端监控
watch -n 1 nvidia-smi
```

## 📊 总结

| 项目 | 作用 | 设置位置 | 你的值 |
|------|------|---------|--------|
| CUDA_VISIBLE_DEVICES | GPU数量 | run_train_direct.sh | 0,1,2,3,4,5,7 (7个) |
| preprocessing_num_workers | CPU进程数 | training_config_direct.json | 8 |
| dataloader_num_workers | 数据加载线程 | training_config_direct.json | 4 |

**这三个数字可以完全不同，没有任何问题！**


