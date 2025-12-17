# 数学模型评估系统

这是一个用于评估数学推理模型的完整评估系统,支持在GSM8K、MATH、IneqMath三个数据集上进行多卡并行评估。

## 📋 功能特性

- ✅ **多数据集支持**: GSM8K、MATH、IneqMath
- ✅ **多卡推理**: 支持DataParallel和DistributedDataParallel两种并行方式
- ✅ **自动答案提取**: 智能提取\boxed{}格式和数值答案
- ✅ **详细评估报告**: 生成JSON、Markdown、HTML格式的评估报告
- ✅ **中间结果保存**: 可选保存模型生成的原始输出
- ✅ **按类别统计**: 支持按主题、难度等维度进行细分统计

## 📦 项目结构

```
/home/yinxuexiong/math/eval/
├── dataset_loader.py          # 数据集加载器
├── model_inference.py         # 模型推理模块
├── evaluator.py               # 答案提取和评估模块
├── run_eval.py                # 主评估脚本
├── report_generator.py        # 报告生成器
├── run_eval_simple.sh         # 简单启动脚本 (DataParallel)
├── run_eval_ddp.sh            # DDP启动脚本 (DistributedDataParallel)
├── README.md                  # 本文件
└── results/                   # 评估结果目录
    └── <model_name>_<timestamp>/
        ├── summary.json       # 评估汇总
        ├── gsm8k_eval_results.json
        ├── math_eval_results.json
        ├── ineqmath_eval_results.json
        ├── report.html        # HTML报告
        └── report.md          # Markdown报告
```

## 🚀 快速开始

### 1. 环境要求

```bash
# Python 3.8+
# PyTorch 2.0+
# transformers
# pandas
# numpy
```

### 2. 基本用法

**方式一: 使用简单脚本 (DataParallel - 推荐用于单机多卡)**

```bash
bash run_eval_simple.sh /path/to/your/model
```

**方式二: 使用DDP脚本 (DistributedDataParallel - 推荐用于大规模训练)**

```bash
# 使用所有可用GPU
bash run_eval_ddp.sh /path/to/your/model

# 指定GPU数量
bash run_eval_ddp.sh /path/to/your/model 4
```

**方式三: 直接使用Python脚本**

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --datasets gsm8k math ineqmath \
    --batch_size 8 \
    --use_multi_gpu \
    --save_intermediate
```

### 3. 命令行参数说明

#### 必需参数

- `--model_path`: 模型权重目录路径

#### 数据集相关

- `--datasets`: 要评估的数据集列表,默认 `gsm8k math ineqmath`
- `--gsm8k_path`: GSM8K数据集路径,默认 `/home/yinxuexiong/math/math_datasets/gsm8k`
- `--math_path`: MATH数据集路径,默认 `/home/yinxuexiong/math/math_datasets/MATH`
- `--ineqmath_path`: IneqMath数据集路径,默认 `/home/yinxuexiong/math/math_datasets/IneqMath`

#### 推理相关

- `--batch_size`: 批次大小,默认 8
- `--max_length`: 最大输入长度,默认 2048
- `--temperature`: 生成温度,默认 0.7
- `--top_p`: nucleus sampling参数,默认 0.9
- `--use_multi_gpu`: 是否使用多GPU,默认 True
- `--use_ddp`: 是否使用DistributedDataParallel

#### 输出相关

- `--output_dir`: 评估结果输出目录,默认 `/home/yinxuexiong/math/eval/results`
- `--save_intermediate`: 是否保存中间生成结果
- `--max_samples`: 每个数据集最大评估样本数 (用于快速测试)

### 4. 示例命令

**评估单个数据集:**

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --datasets gsm8k \
    --batch_size 16
```

**快速测试 (每个数据集只评估100个样本):**

```bash
python run_eval.py \
    --model_path /path/to/your/model \
    --max_samples 100 \
    --batch_size 16
```

**使用4张GPU进行DDP评估:**

```bash
torchrun --nproc_per_node=4 run_eval.py \
    --model_path /path/to/your/model \
    --use_multi_gpu \
    --use_ddp \
    --batch_size 8
```

## 📊 生成评估报告

评估完成后,会自动在结果目录生成 `summary.json`。可以使用报告生成器生成更友好的HTML或Markdown报告:

```bash
# 生成HTML和Markdown报告
python report_generator.py \
    --results_dir /home/yinxuexiong/math/eval/results/<model_name>_<timestamp> \
    --format both

# 只生成HTML报告
python report_generator.py \
    --results_dir /home/yinxuexiong/math/eval/results/<model_name>_<timestamp> \
    --format html

# 只生成Markdown报告
python report_generator.py \
    --results_dir /home/yinxuexiong/math/eval/results/<model_name>_<timestamp> \
    --format markdown
```

## 📈 输出说明

### 评估结果文件

1. **summary.json**: 评估汇总信息
   ```json
   {
     "model_path": "/path/to/model",
     "timestamp": "20231212_123456",
     "datasets": {
       "gsm8k": {
         "total": 1319,
         "correct": 1100,
         "accuracy": 0.8340
       }
     }
   }
   ```

2. **{dataset}_eval_results.json**: 详细评估结果
   - 包含每个样本的评估详情
   - 按主题/难度的统计信息

3. **{dataset}_generated.json**: 模型生成的原始输出 (如果使用 `--save_intermediate`)

4. **report.html**: 可视化HTML报告

5. **report.md**: Markdown格式报告

### 终端输出示例

```
================================================================================
开始评估模型: /path/to/your/model
输出目录: /home/yinxuexiong/math/eval/results/model_20231212_123456
评估数据集: gsm8k, math, ineqmath
使用多GPU: True
可用GPU数量: 4
================================================================================

从 /path/to/your/model 加载模型...
使用DataParallel, GPU数量: 4
模型加载完成!

================================================================================
评估数据集: gsm8k
================================================================================

[1/4] 加载数据集...
  加载了 1319 条数据

[2/4] 模型推理...
生成中: 100%|██████████████████████████████| 165/165 [10:23<00:00,  3.78s/it]

[3/4] 评估结果...

[4/4] 保存结果...
评估结果已保存到: .../gsm8k_eval_results.json

============================================================
数据集: gsm8k
============================================================
总样本数: 1319
正确数: 1100
准确率: 0.8340 (83.40%)
============================================================

...
```

## 🔧 自定义和扩展

### 1. 添加新数据集

在 `dataset_loader.py` 中添加新的加载函数:

```python
def _load_new_dataset(self, dataset_path: str) -> List[Dict[str, Any]]:
    # 实现数据加载逻辑
    pass
```

### 2. 自定义提示格式

在 `model_inference.py` 的 `format_prompt` 方法中修改:

```python
def format_prompt(self, problem: str) -> str:
    # 自定义提示格式
    prompt = f"Your custom prompt: {problem}"
    return prompt
```

### 3. 自定义答案提取逻辑

在 `evaluator.py` 中修改 `AnswerExtractor` 类的方法。

## 📝 注意事项

1. **GPU内存**: 根据模型大小和可用GPU内存调整 `batch_size`
2. **数据路径**: 确保数据集路径正确
3. **模型格式**: 支持HuggingFace格式的模型
4. **DDP vs DataParallel**: 
   - DataParallel更简单,适合单机多卡
   - DistributedDataParallel性能更好,适合大规模训练
5. **温度参数**: 
   - 对于数学问题,建议使用较低的温度 (0.1-0.3)
   - 如果需要多样性,可以使用较高的温度 (0.7-1.0)

## 🐛 故障排查

### 问题1: CUDA out of memory

**解决方案**: 减小 `batch_size` 或使用更少的GPU

### 问题2: 数据集加载失败

**解决方案**: 检查数据集路径是否正确,文件是否存在

### 问题3: DDP初始化失败

**解决方案**: 确保使用 `torchrun` 或 `torch.distributed.launch` 启动脚本

### 问题4: 答案提取不准确

**解决方案**: 
- 检查模型输出格式
- 在 `evaluator.py` 中调整答案提取逻辑
- 使用 `--save_intermediate` 查看原始输出

## 📚 数据集说明

### GSM8K
- **类型**: 小学数学应用题
- **样本数**: ~1,319 (test)
- **答案格式**: 数值,格式为 `#### 答案`

### MATH
- **类型**: 高中数学竞赛题
- **样本数**: ~5,000 (test)
- **答案格式**: LaTeX格式
- **包含**: 主题分类、难度等级

### IneqMath
- **类型**: 不等式数学问题
- **样本数**: 根据数据集而定
- **答案格式**: 数学表达式

## 📧 联系与支持

如有问题或建议,请提交issue或联系开发者。

## 📄 许可证

本项目遵循MIT许可证。

---

*最后更新: 2023-12-12*


