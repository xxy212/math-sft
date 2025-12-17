# 快速开始指南

## 🚀 最简单的使用方式

### 步骤1: 测试数据加载

首先确保数据集能正常加载:

```bash
cd /home/yinxuexiong/math/eval
python test_loader.py
```

如果看到"所有数据集加载成功!",说明数据准备就绪。

### 步骤2: 运行评估

**最简单的方式 - 使用脚本:**

```bash
cd /home/yinxuexiong/math/eval
bash run_eval_simple.sh /path/to/your/model
```

**指定具体参数:**

```bash
cd /home/yinxuexiong/math/eval
python run_eval.py \
    --model_path /path/to/your/model \
    --datasets gsm8k math ineqmath \
    --batch_size 8 \
    --use_multi_gpu \
    --save_intermediate
```

### 步骤3: 查看结果

评估完成后,结果会保存在 `/home/yinxuexiong/math/eval/results/` 目录下。

**查看汇总结果:**

```bash
cat /home/yinxuexiong/math/eval/results/<model_name>_<timestamp>/summary.json
```

**生成可视化报告:**

```bash
cd /home/yinxuexiong/math/eval
python report_generator.py \
    --results_dir results/<model_name>_<timestamp> \
    --format both
```

然后打开生成的 `report.html` 文件查看详细报告。

## 📝 常用场景

### 场景1: 快速测试(只评估少量样本)

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --max_samples 10 \
    --batch_size 4
```

### 场景2: 只评估单个数据集

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --datasets gsm8k \
    --batch_size 16
```

### 场景3: 使用DDP进行多卡评估

```bash
# 使用4张GPU
bash run_eval_ddp.sh /path/to/your/model 4
```

或者:

```bash
torchrun --nproc_per_node=4 run_eval.py \
    --model_path /path/to/your/model \
    --use_multi_gpu \
    --use_ddp \
    --batch_size 8
```

### 场景4: 调整生成参数

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --temperature 0.1 \
    --top_p 0.95 \
    --batch_size 8
```

## 📊 理解输出结果

### 目录结构

```
results/
└── <model_name>_<timestamp>/
    ├── summary.json                    # 总体汇总
    ├── gsm8k_eval_results.json        # GSM8K详细结果
    ├── math_eval_results.json         # MATH详细结果  
    ├── ineqmath_eval_results.json     # IneqMath详细结果
    ├── gsm8k_generated.json           # GSM8K生成结果(可选)
    ├── math_generated.json            # MATH生成结果(可选)
    ├── ineqmath_generated.json        # IneqMath生成结果(可选)
    ├── report.html                    # HTML报告
    └── report.md                      # Markdown报告
```

### summary.json 示例

```json
{
  "model_path": "/path/to/your/model",
  "timestamp": "20231212_123456",
  "datasets": {
    "gsm8k": {
      "total": 1319,
      "correct": 1100,
      "accuracy": 0.8340
    },
    "math": {
      "total": 500,
      "correct": 350,
      "accuracy": 0.7000
    }
  },
  "config": {
    "batch_size": 8,
    "temperature": 0.7,
    "gpu_count": 4
  }
}
```

## ⚙️ 常见问题

### Q1: 如何检查GPU是否被使用?

在评估运行时,另开一个终端执行:

```bash
watch -n 1 nvidia-smi
```

应该能看到所有GPU都有负载。

### Q2: 内存不足怎么办?

减小批次大小:

```bash
python run_eval.py --model_path /path/to/your/model --batch_size 2
```

### Q3: 如何修改提示词格式?

编辑 `model_inference.py` 文件中的 `format_prompt` 方法。

### Q4: 评估一个数据集大概需要多久?

取决于:
- 模型大小
- GPU数量和性能
- 批次大小
- 数据集大小

示例: 使用4张A100 GPU,batch_size=8,评估GSM8K(1319个样本)大约需要10-20分钟。

## 🎯 完整示例

```bash
# 1. 进入评估目录
cd /home/yinxuexiong/math/eval

# 2. 测试数据加载
python test_loader.py

# 3. 运行评估(假设模型在 /home/yinxuexiong/math/model/my_model)
bash run_eval_simple.sh /home/yinxuexiong/math/model/my_model

# 4. 等待评估完成...

# 5. 查看结果目录
ls -lh results/

# 6. 生成报告(假设结果在 results/my_model_20231212_123456)
python report_generator.py \
    --results_dir results/my_model_20231212_123456 \
    --format both

# 7. 查看HTML报告
# 用浏览器打开 results/my_model_20231212_123456/report.html

# 8. 查看Markdown报告
cat results/my_model_20231212_123456/report.md
```

## 💡 提示

1. **第一次运行**: 建议先用 `--max_samples 10` 测试,确保流程正常
2. **批次大小**: 根据GPU内存调整,建议从小值开始尝试
3. **温度参数**: 数学问题建议使用较低温度(0.1-0.3)获得更确定的答案
4. **保存中间结果**: 使用 `--save_intermediate` 可以查看模型的原始输出
5. **多次评估**: 不同时间戳的结果会保存在不同目录,不会互相覆盖

## 📞 获取帮助

查看所有命令行参数:

```bash
python run_eval.py --help
```

查看报告生成器参数:

```bash
python report_generator.py --help
```


