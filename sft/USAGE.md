# 使用指南

## 📋 完整工作流程

### 步骤1: 环境检查

在开始之前，先检查环境配置是否正确：

```bash
cd /home/yinxuexiong/math/sft
python3 check_env.py
```

如果环境检查未通过，请按照提示修复问题。

### 步骤2: 安装依赖（如需要）

```bash
pip install -r requirements.txt
```

### 步骤3: 准备训练数据

从Nemotron-CC-Math-v1数据集中随机抽取30%数据：

```bash
bash run_prepare_data.sh
```

**执行时间：** 约10-30分钟（取决于数据集大小和磁盘速度）

**输出文件：**
- `/home/yinxuexiong/math/sft/data/train_data.jsonl` - 训练数据
- `/home/yinxuexiong/math/sft/data/data_stats.json` - 数据统计信息

### 步骤4: 配置GPU

修改 `run_train.sh` 中的GPU配置：

```bash
# 编辑run_train.sh
nano run_train.sh

# 修改这一行，根据你的GPU数量调整：
# export CUDA_VISIBLE_DEVICES=0,1,2,3  # 例如使用4张GPU
# export CUDA_VISIBLE_DEVICES=0,1      # 例如使用2张GPU
```

### 步骤5: 启动TensorBoard（可选但推荐）

在单独的终端窗口中启动TensorBoard：

```bash
bash start_tensorboard.sh
```

然后在浏览器中访问：http://localhost:6006

### 步骤6: 启动训练

```bash
bash run_train.sh
```

**或者在后台运行：**

```bash
nohup bash run_train.sh > training.log 2>&1 &
```

### 步骤7: 监控训练进度

**方法1: 使用监控脚本**

```bash
bash monitor_training.sh
```

**方法2: 查看TensorBoard**

浏览器访问：http://localhost:6006

**方法3: 查看日志文件**

```bash
# 实时查看训练日志
tail -f /home/yinxuexiong/math/sft/output/trainer_log.txt

# 查看GPU使用情况
watch -n 1 nvidia-smi
```

## 🎛️ 高级配置

### 调整训练参数

编辑 `training_config.json`:

```json
{
  "num_train_epochs": 3,              // 训练轮数
  "per_device_train_batch_size": 2,   // 每GPU的batch size
  "gradient_accumulation_steps": 8,    // 梯度累积
  "learning_rate": 2e-5,              // 学习率
  "save_steps": 500,                  // checkpoint保存频率
  "max_seq_length": 2048              // 最大序列长度
}
```

### 调整数据采样比例

如果想使用不同的采样比例，编辑 `run_prepare_data.sh`:

```bash
python prepare_data.py \
    --sample_ratio 0.5 \  # 改为50%
    --subset 3 \          # 或者使用其他子集
    ...
```

### 使用不同的DeepSpeed配置

项目默认使用ZeRO-3配置。如果你想使用其他配置：

**ZeRO-2配置（更快但需要更多显存）：**

修改 `ds_config.json` 中的 `"stage": 2`

**关闭CPU offload（如果显存充足）：**

在 `ds_config.json` 中删除或注释掉 `offload_optimizer` 和 `offload_param` 部分。

## 📊 训练后处理

### 查看训练结果

```bash
# 查看所有checkpoints
ls -lh /home/yinxuexiong/math/sft/output/

# 查看训练指标
cat /home/yinxuexiong/math/sft/output/trainer_state.json
```

### 使用训练好的模型

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "/home/yinxuexiong/math/sft/output"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    device_map="auto"
)

# 推理
prompt = "### 指令:\n解决这个数学问题：2+2等于多少？\n\n### 回答:\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 转换为普通格式（去除DeepSpeed特定格式）

如果需要将DeepSpeed checkpoint转换为普通PyTorch格式：

```bash
cd /home/yinxuexiong/math/sft/output

python zero_to_fp32.py . pytorch_model.bin
```

## ⚡ 性能优化建议

### 1. 显存优化（如果遇到OOM）

```json
// training_config.json
{
  "per_device_train_batch_size": 1,      // 减小batch size
  "gradient_accumulation_steps": 16,     // 增加梯度累积
  "max_seq_length": 1024,                // 减小序列长度
  "gradient_checkpointing": true         // 启用梯度检查点
}
```

### 2. 训练加速

```json
// training_config.json
{
  "use_flash_attention_2": true,         // 使用Flash Attention（需安装）
  "bf16": true,                          // 使用BF16（A100/H100）
  "fp16": false,
  "dataloader_num_workers": 8            // 增加数据加载线程
}
```

```json
// ds_config.json - 使用ZeRO-2替代ZeRO-3
{
  "zero_optimization": {
    "stage": 2,  // 从3改为2
    // 注释掉offload相关配置以获得更快速度
  }
}
```

### 3. 数据处理优化

```bash
# 使用更多的预处理进程
python prepare_data.py --preprocessing_num_workers 16
```

## 🔧 常见问题解决

### Q1: CUDA Out of Memory

**A:** 
1. 减小 `per_device_train_batch_size` 到 1
2. 减小 `max_seq_length` 到 1024 或更小
3. 确保 `gradient_checkpointing` 为 true
4. 检查 DeepSpeed 的 CPU offload 是否启用

### Q2: 训练速度很慢

**A:**
1. 检查是否所有GPU都在使用：`nvidia-smi`
2. 考虑使用ZeRO-2替代ZeRO-3
3. 关闭CPU offload（如果显存充足）
4. 启用Flash Attention 2

### Q3: DeepSpeed初始化失败

**A:**
```bash
# 重新安装DeepSpeed
pip uninstall deepspeed -y
pip install deepspeed --upgrade

# 检查CUDA版本
nvcc --version
python -c "import torch; print(torch.version.cuda)"
```

### Q4: 数据加载错误

**A:**
```bash
# 清理并重新生成数据
rm -rf /home/yinxuexiong/math/sft/data
bash run_prepare_data.sh
```

### Q5: TensorBoard不显示数据

**A:**
1. 确认训练已经开始并运行了一段时间
2. 刷新浏览器页面
3. 检查日志目录：`ls -lh /home/yinxuexiong/math/sft/logs/`
4. 重启TensorBoard：`pkill tensorboard && bash start_tensorboard.sh`

## 📈 预期结果

### 训练时间估算

**硬件配置：4×A100 (80GB)**
- 数据准备：~20分钟
- 每个epoch：~4-6小时（取决于数据量）
- 总训练时间（3 epochs）：~12-18小时

**硬件配置：4×V100 (32GB)**
- 数据准备：~20分钟
- 每个epoch：~8-12小时
- 总训练时间（3 epochs）：~24-36小时

### 显存使用

**ZeRO-3 + CPU Offload：**
- 每GPU显存：~20-30GB
- 最小要求：24GB显存的GPU（如RTX 3090, A5000）

**ZeRO-2：**
- 每GPU显存：~40-50GB
- 推荐：40GB+显存的GPU（如A100）

### Loss曲线

正常的训练loss应该：
1. 初始loss: ~2.5-3.5
2. 稳定下降
3. 最终loss: ~1.0-1.5（取决于数据质量）

在TensorBoard中查看loss曲线，如果：
- Loss不下降：学习率可能太小，尝试增大到 5e-5
- Loss震荡剧烈：学习率可能太大，尝试减小到 1e-5
- Loss突然上升：可能遇到坏数据，检查数据质量

## 💾 备份和恢复

### 备份重要文件

```bash
# 备份最佳checkpoint
cp -r /home/yinxuexiong/math/sft/output/checkpoint-best /path/to/backup/

# 备份配置文件
tar -czf config_backup.tar.gz *.json *.sh *.py
```

### 从checkpoint恢复训练

如果训练中断，可以从最后的checkpoint恢复：

```bash
# run_train.sh 中的训练命令会自动检测并恢复
# 或者手动指定：
deepspeed --num_gpus=4 train.py training_config.json \
    --resume_from_checkpoint /home/yinxuexiong/math/sft/output/checkpoint-1000
```

## 📚 更多资源

- [DeepSpeed文档](https://www.deepspeed.ai/)
- [Transformers文档](https://huggingface.co/docs/transformers/)
- [Qwen模型文档](https://github.com/QwenLM/Qwen)
- [Nemotron-CC-Math数据集](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1)


