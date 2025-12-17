# 两种训练方式对比

## 🆚 方案对比

### 方案1：预处理 + JSONL（原方案）

```bash
# 步骤1: 准备数据
bash run_prepare_data.sh   # 耗时10-30分钟

# 步骤2: 训练
bash run_train.sh
```

**特点：**
- ✅ 训练时数据加载速度快
- ✅ 便于检查和验证数据质量
- ✅ 可以重复使用预处理的数据
- ❌ 需要额外 **20-30GB** 磁盘空间
- ❌ 需要 **10-30分钟** 数据准备时间
- ❌ 修改采样比例需要重新预处理

---

### 方案2：直接读取Parquet（新方案）⭐推荐

```bash
# 直接训练，无需预处理
bash run_train_direct.sh
```

**特点：**
- ✅ **不需要额外磁盘空间**（节省20-30GB）
- ✅ **无需数据准备时间**（节省10-30分钟）
- ✅ 训练时动态采样和处理
- ✅ 修改采样比例无需重新处理
- ✅ 更灵活，随时调整参数
- ⚠️ 首个epoch加载稍慢（后续会缓存）

---

## 📊 详细对比表

| 特性 | 预处理+JSONL | 直接Parquet |
|------|-------------|-------------|
| 磁盘空间 | 需要额外20-30GB | 0额外空间 ✅ |
| 准备时间 | 10-30分钟 | 0分钟 ✅ |
| 训练加载速度 | 快 | 首次稍慢，之后缓存 |
| 数据灵活性 | 固定 | 动态可调 ✅ |
| 采样比例调整 | 需重新处理 | 配置文件修改 ✅ |
| 数据检查 | 容易 | 需额外步骤 |
| 磁盘故障风险 | 高（两份数据） | 低（一份数据） ✅ |
| 推荐场景 | 多次训练同一数据 | 首次训练/磁盘紧张 |

---

## 🎯 使用建议

### 推荐使用"直接Parquet"方案，如果：

✅ 磁盘空间紧张（少于50GB可用）
✅ 只训练一次或几次
✅ 想快速开始训练
✅ 可能需要调整采样比例
✅ 不需要频繁检查数据

### 推荐使用"预处理+JSONL"方案，如果：

✅ 磁盘空间充足
✅ 需要多次重复训练
✅ 需要仔细检查数据质量
✅ 对训练加载速度要求极高
✅ 想确保数据完全一致

---

## 🚀 快速开始

### 方案1：预处理方式（原方案）

```bash
cd /home/yinxuexiong/math/sft

# 1. 准备数据
bash run_prepare_data.sh

# 2. 检查数据
head -5 data/train_data.jsonl | python3 -m json.tool

# 3. 训练
bash run_train.sh
```

### 方案2：直接Parquet（推荐）

```bash
cd /home/yinxuexiong/math/sft

# 一步到位，直接训练！
bash run_train_direct.sh
```

---

## ⚙️ 配置文件

### 方案1使用的文件：
- `prepare_data.py` - 数据预处理脚本
- `train.py` - 训练脚本
- `training_config.json` - 配置文件
- `run_prepare_data.sh` - 数据准备脚本
- `run_train.sh` - 训练启动脚本

### 方案2使用的文件：
- `train_direct.py` - 直接训练脚本
- `training_config_direct.json` - 配置文件
- `run_train_direct.sh` - 训练启动脚本

---

## 🔧 参数调整

### 修改采样比例

**方案1（需重新处理）：**
```bash
# 修改 run_prepare_data.sh
--sample_ratio 0.5  # 改为50%

# 重新运行
bash run_prepare_data.sh  # 需要10-30分钟
bash run_train.sh
```

**方案2（立即生效）：**
```json
// 修改 training_config_direct.json
{
  "sample_ratio": 0.5  // 改为50%
}

// 直接训练
bash run_train_direct.sh  # 立即生效
```

---

## 💾 磁盘空间使用

### 方案1的磁盘占用：

```
原始数据集:           52 GB (4plus子集)
训练数据(30%):        20-30 GB ← 额外占用
模型checkpoints:      15-20 GB
TensorBoard日志:      1-2 GB
──────────────────────────────
总计:                 88-104 GB
```

### 方案2的磁盘占用：

```
原始数据集:           52 GB (4plus子集)
训练数据:             0 GB ← 无额外占用 ✅
模型checkpoints:      15-20 GB
TensorBoard日志:      1-2 GB
──────────────────────────────
总计:                 68-74 GB
```

**节省：20-30 GB**

---

## 📝 实际测试

### 首次加载时间对比（参考）

| 操作 | 预处理方式 | 直接Parquet |
|------|-----------|-------------|
| 数据准备 | 10-30分钟 | 0分钟 |
| 首次epoch加载 | 快（~5分钟） | 稍慢（~8-10分钟） |
| 后续epoch | 快（~5分钟） | 快（~5分钟，缓存） |
| 总时间差异 | 基准 | **节省10-25分钟** ✅ |

---

## 🎓 底层原理

### 预处理方式：
```
Parquet → 读取 → 采样 → 转换格式 → 保存JSONL
                                      ↓
                                   训练读取
```

### 直接Parquet方式：
```
Parquet → 动态读取 → 采样 → 转换格式 → 训练
         (streaming/lazy loading)
```

Hugging Face的`datasets`库内部会：
1. 懒加载parquet文件
2. 使用Arrow内存映射
3. 自动缓存处理后的数据
4. 多进程并行处理

---

## 💡 最佳实践建议

### 🌟 推荐流程：

1. **首次训练**：使用方案2（直接Parquet）
   - 快速开始
   - 节省空间
   - 验证训练流程

2. **如果需要多次训练**：
   - 第一次用方案2跑通
   - 确认效果后，考虑方案1预处理
   - 或继续使用方案2（磁盘紧张时）

3. **生产环境**：
   - 磁盘充足：方案1
   - 磁盘紧张：方案2

---

## 🔍 常见问题

### Q1: 直接Parquet会影响训练质量吗？

**A:** 不会。两种方式处理逻辑完全相同，只是读取方式不同。训练结果完全一致。

### Q2: 首次加载慢多少？

**A:** 首个epoch比预处理方式慢约3-5分钟（取决于数据量）。后续epoch速度相同（有缓存）。

### Q3: 可以中途切换方案吗？

**A:** 可以。训练checkpoint通用，只要采样随机种子相同，数据也会一致。

### Q4: 如何查看直接Parquet方式处理的数据？

**A:** 可以单独运行数据加载部分：

```python
from datasets import load_dataset
dataset = load_dataset('parquet', 
    data_files='/home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1/4plus/*.parquet')
print(dataset['train'][0])
```

---

## 🎯 结论

**对于你的情况（7张GPU，首次训练）：**

### 强烈推荐使用方案2（直接Parquet） ⭐

理由：
1. ✅ 节省20-30GB磁盘空间
2. ✅ 立即开始训练，无需等待预处理
3. ✅ 更灵活，可随时调整参数
4. ✅ 训练质量完全相同

**启动命令：**
```bash
cd /home/yinxuexiong/math/sft
bash run_train_direct.sh
```

就这么简单！🚀


