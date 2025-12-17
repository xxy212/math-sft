# 训练问题排查记录

## 问题 1: 磁盘空间不足 (已解决 ✅)

### 问题描述
```
OSError: [Errno 28] No space left on device
```

### 原因分析
1. HuggingFace datasets 默认缓存在 `~/.cache/huggingface/datasets/`
2. 加载 58G 的 parquet 数据会生成 1.4T 的 arrow 缓存
3. `/home` 分区只有 1.7T,很快被填满

### 解决方案
1. **修改缓存路径**: 将缓存目录设置到 `/data_16tb_01/` (有 1.4T 可用空间)
   - 创建软链接: `ln -sf /data_16tb_01/yinxuexiong/math/huggingface_cache /home/yinxuexiong/math/sft/hf_cache`
   - 训练脚本自动使用该缓存目录

2. **采样加载**: 使用 `split="train[:1%]"` 只加载 1% 的数据
   - 配置文件中 `sample_ratio: 0.0001` 会被转换为至少 1%
   - 这样缓存只需约 14G 而不是 1.4T

3. **清理旧缓存**:
   ```bash
   rm -rf ~/.cache/huggingface/datasets/parquet/
   ```

---

## 问题 2: transformers 版本兼容性问题 (已解决 ✅)

### 问题描述
```
AttributeError: 'AdamW' object has no attribute 'train'
```

### 原因分析
- `transformers 4.51.0` (最新版) 与 `accelerate 0.33.0` 存在兼容性bug
- 在 `accelerate/optimizer.py` 中调用了 `self.optimizer.train()`
- 但 PyTorch 的 AdamW 优化器没有 `train()` 方法

### 解决方案
降级到稳定版本:
```bash
pip install transformers==4.44.2 --upgrade
```

### 当前版本
- torch: 2.1.2
- transformers: 4.44.2 ✅
- accelerate: 0.33.0 ✅
- datasets: (检查版本)

---

## 当前配置摘要

### 磁盘使用
- 缓存位置: `/data_16tb_01/yinxuexiong/math/huggingface_cache/` (185G 已使用)
- 输出位置: `/data_16tb_01/yinxuexiong/model/qwen3-8b-math-sft/`
- 可用空间: 1.4T - 185G = 1.2T+

### 训练配置
- 数据采样: 1% (从 sample_ratio: 0.0001 转换而来)
- GPU: 7 卡 (0,1,2,3,4,5,7)
- Batch size: 2 per device
- Gradient accumulation: 8 steps
- Max sequence length: 2048
- Epochs: 3

---

## 如何重新开始训练

1. **检查环境**:
   ```bash
   conda activate vcf
   pip list | grep -E "transformers|accelerate|torch"
   ```

2. **启动训练**:
   ```bash
   cd /home/yinxuexiong/math/sft
   bash run_train.sh
   ```

3. **监控训练** (在另一个终端):
   ```bash
   # 查看 GPU 使用情况
   watch -n 2 nvidia-smi
   
   # 查看缓存增长
   watch -n 5 "du -sh /data_16tb_01/yinxuexiong/math/huggingface_cache/"
   
   # 启动 TensorBoard (可选)
   tensorboard --logdir=/home/yinxuexiong/math/sft/logs --port=6006
   ```

---

## 预期的训练流程

1. **阶段1: 加载数据** (~2-5分钟)
   - 加载 parquet 文件
   - 生成 arrow 缓存
   - 只加载 1% 的数据

2. **阶段2: 数据预处理** (~5-15分钟)
   - Tokenization (8个并行进程)
   - 生成处理后的缓存
   - 会看到进度条: `Tokenizing dataset: 0%|...`

3. **阶段3: 正式训练** (数小时)
   - GPU 使用率接近 100%
   - 每 10 steps 输出一次日志
   - 每 500 steps 保存一次 checkpoint

---

## 常见问题

### Q: 训练看起来"卡住"了?
A: 数据预处理阶段会比较慢,请耐心等待。可以通过 `nvidia-smi` 查看 GPU 是否在工作。

### Q: 还是报空间不足?
A: 检查 `/data_16tb_01/` 的可用空间:
```bash
df -h /data_16tb_01/
```

### Q: 如何调整采样率?
A: 修改 `config.json` 中的 `sample_ratio`,但会被转换为至少 1%。如果要更少数据,需要修改训练脚本中的 `max(1, int(...))` 逻辑。

---

最后更新: 2025-12-11 18:30


