# 项目结构说明

## 📁 目录结构

```
/home/yinxuexiong/math/eval/
│
├── 核心模块
│   ├── __init__.py                    # 包初始化文件
│   ├── dataset_loader.py              # 数据集加载器
│   ├── model_inference.py             # 模型推理模块
│   ├── evaluator.py                   # 答案提取和评估模块
│   └── report_generator.py            # 报告生成器
│
├── 主程序
│   ├── run_eval.py                    # 主评估脚本
│   ├── run_eval_simple.sh             # 简单启动脚本(DataParallel)
│   └── run_eval_ddp.sh                # DDP启动脚本(DistributedDataParallel)
│
├── 测试和示例
│   ├── test_loader.py                 # 数据加载器测试
│   └── example_usage.py               # Python API使用示例
│
├── 配置和文档
│   ├── requirements.txt               # Python依赖
│   ├── config_example.json            # 配置文件示例
│   ├── README.md                      # 详细文档
│   ├── QUICK_START.md                 # 快速开始指南
│   └── PROJECT_STRUCTURE.md           # 本文件
│
└── 结果目录
    └── results/                       # 评估结果存储目录
        └── <model_name>_<timestamp>/
            ├── summary.json           # 汇总结果
            ├── *_eval_results.json    # 详细评估结果
            ├── *_generated.json       # 生成的中间结果
            ├── report.html            # HTML报告
            └── report.md              # Markdown报告
```

## 📄 文件说明

### 核心模块

#### `dataset_loader.py`
- **功能**: 统一的数据集加载接口
- **支持格式**: parquet (GSM8K), jsonl (MATH), json (IneqMath)
- **输出**: 统一的数据格式 `{'problem': str, 'answer': str, 'id': str}`
- **主要类**: `DatasetLoader`

#### `model_inference.py`
- **功能**: 模型推理和文本生成
- **支持**: DataParallel, DistributedDataParallel
- **主要类**: `ModelInference`, `MathDataset`
- **可定制**: `format_prompt()` 方法用于自定义提示格式

#### `evaluator.py`
- **功能**: 答案提取、标准化和评估
- **答案提取**: 支持 `\boxed{}` 格式和数值提取
- **评估指标**: 准确率、分类别统计
- **主要类**: `AnswerExtractor`, `MathEvaluator`

#### `report_generator.py`
- **功能**: 生成可视化评估报告
- **输出格式**: HTML, Markdown
- **主要类**: `ReportGenerator`

### 主程序

#### `run_eval.py`
- **功能**: 主评估脚本
- **用法**: `python run_eval.py --model_path <path> [options]`
- **特性**:
  - 命令行参数解析
  - 多数据集批量评估
  - 结果自动保存
  - 进度显示

#### `run_eval_simple.sh`
- **功能**: 简化的启动脚本
- **用法**: `bash run_eval_simple.sh <model_path>`
- **使用场景**: 单机多卡,使用DataParallel

#### `run_eval_ddp.sh`
- **功能**: DDP启动脚本
- **用法**: `bash run_eval_ddp.sh <model_path> [num_gpus]`
- **使用场景**: 分布式训练,性能更优

### 测试和示例

#### `test_loader.py`
- **功能**: 测试数据加载器
- **用法**: `python test_loader.py`
- **检查**: 数据路径正确性、数据格式

#### `example_usage.py`
- **功能**: Python API使用示例
- **内容**:
  - 基础评估流程
  - 自定义提示和答案提取
  - 结果分析和对比
  - 批量评估

### 配置和文档

#### `requirements.txt`
- **功能**: Python依赖列表
- **安装**: `pip install -r requirements.txt`

#### `config_example.json`
- **功能**: 配置文件示例
- **用途**: 可扩展为配置文件驱动的评估

#### `README.md`
- **功能**: 完整的项目文档
- **内容**: 功能介绍、安装、使用、自定义、故障排查

#### `QUICK_START.md`
- **功能**: 快速开始指南
- **内容**: 最简单的使用方式、常用场景、完整示例

## 🔄 数据流

```
数据集文件 (parquet/jsonl/json)
    ↓
DatasetLoader.load_dataset()
    ↓
统一格式数据 [{'problem': ..., 'answer': ..., 'id': ...}, ...]
    ↓
ModelInference.infer_dataset()
    ↓
带生成结果的数据 [{'problem': ..., 'answer': ..., 'generated_answer': ...}, ...]
    ↓
MathEvaluator.evaluate_dataset()
    ↓
评估结果 {'total': ..., 'correct': ..., 'accuracy': ..., 'detailed_results': [...]}
    ↓
保存 JSON 文件
    ↓
ReportGenerator.generate_html_report()
    ↓
HTML/Markdown 报告
```

## 🎯 使用场景

### 场景1: 新模型评估
```bash
# 完整评估
python run_eval.py --model_path /path/to/new_model --save_intermediate

# 查看结果
python report_generator.py --results_dir results/<latest>
```

### 场景2: 快速验证
```bash
# 只评估少量样本
python run_eval.py --model_path /path/to/model --max_samples 10
```

### 场景3: 批量对比
```bash
# 评估多个模型
for model in model_v1 model_v2 model_v3; do
    python run_eval.py --model_path /path/to/$model
done

# 对比结果
python -c "
import json
from pathlib import Path
for d in Path('results').glob('*/summary.json'):
    with open(d) as f:
        data = json.load(f)
    print(f\"{d.parent.name}: {data['datasets']['gsm8k']['accuracy']:.4f}\")
"
```

### 场景4: 单数据集深入分析
```bash
# 只评估MATH数据集
python run_eval.py \
    --model_path /path/to/model \
    --datasets math \
    --save_intermediate

# 分析错误样例
python -c "
import json
with open('results/<latest>/math_eval_results.json') as f:
    data = json.load(f)
errors = [r for r in data['detailed_results'] if not r['is_correct']]
print(f'错误数: {len(errors)}')
for e in errors[:5]:
    print(f\"ID: {e['id']}, GT: {e['normalized_gt']}, Pred: {e['extracted_answer']}\")
"
```

## 🛠️ 扩展指南

### 添加新数据集

1. 在 `dataset_loader.py` 中添加加载方法:
```python
def _load_new_dataset(self, dataset_path: str) -> List[Dict[str, Any]]:
    # 实现加载逻辑
    pass
```

2. 更新支持列表:
```python
self.supported_datasets = ['gsm8k', 'math', 'ineqmath', 'new_dataset']
```

3. 在 `load_dataset` 中添加分支:
```python
elif dataset_name == 'new_dataset':
    return self._load_new_dataset(dataset_path)
```

### 自定义答案评估

在 `evaluator.py` 中修改或扩展 `_compare_answers` 方法。

### 自定义报告格式

继承 `ReportGenerator` 类并重写生成方法。

## 📊 性能优化

### GPU利用率
- 调整 `batch_size`
- 使用 DDP 代替 DataParallel
- 确保数据加载不是瓶颈

### 内存优化
- 减小 `batch_size`
- 使用 `torch.bfloat16` 或 `torch.float16`
- 使用 `device_map="auto"`

### 速度优化
- 增大 `batch_size` (在内存允许的情况下)
- 使用更快的 tokenizer
- 考虑使用 vLLM 等推理优化库

## 🔍 调试技巧

### 查看原始生成结果
```bash
python run_eval.py --model_path <path> --save_intermediate --max_samples 10
cat results/<latest>/<dataset>_generated.json | jq '.[0].generated_answer'
```

### 测试答案提取
```python
from evaluator import AnswerExtractor
extractor = AnswerExtractor()
text = "The answer is \\boxed{42}"
print(extractor.extract_boxed_answer(text))
```

### 检查数据加载
```bash
python test_loader.py
```

### 查看GPU使用情况
```bash
watch -n 1 nvidia-smi
```

## 📝 开发规范

- 所有Python文件使用UTF-8编码
- 函数和类添加docstring
- 重要配置使用命令行参数
- 错误处理和日志记录
- 代码格式遵循PEP 8

## 🎓 学习资源

- **transformers文档**: https://huggingface.co/docs/transformers
- **PyTorch DDP教程**: https://pytorch.org/tutorials/intermediate/ddp_tutorial.html
- **数据集**: GSM8K, MATH, IneqMath论文和数据集页面


