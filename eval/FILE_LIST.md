# 文件清单

## 📋 所有文件列表

### 核心模块 (4个)
1. **dataset_loader.py** (4.7KB)
   - 数据集加载器,支持GSM8K、MATH、IneqMath三个数据集
   - 统一数据格式输出

2. **model_inference.py** (7.1KB)
   - 模型推理模块
   - 支持DataParallel和DistributedDataParallel
   - 可自定义提示格式

3. **evaluator.py** (9.2KB)
   - 答案提取和评估模块
   - 智能提取\boxed{}和数值答案
   - 支持按类别统计

4. **report_generator.py** (14KB)
   - 报告生成器
   - 生成HTML和Markdown格式报告

### 主程序 (3个)
5. **run_eval.py** (7.6KB)
   - 主评估脚本
   - 完整的命令行参数支持
   - 自动化评估流程

6. **run_eval_simple.sh** (674B) 🔧
   - DataParallel启动脚本
   - 最简单的使用方式

7. **run_eval_ddp.sh** (883B) 🔧
   - DistributedDataParallel启动脚本
   - 性能更优的多卡方案

### 测试和示例 (2个)
8. **test_loader.py** (2.0KB)
   - 数据加载器测试脚本
   - 验证三个数据集是否可用

9. **example_usage.py** (7.6KB)
   - Python API使用示例
   - 6个示例场景

### 配置和文档 (7个)
10. **__init__.py** (422B)
    - 包初始化文件
    - 导出主要类和函数

11. **requirements.txt** (92B)
    - Python依赖列表
    - 6个核心依赖包

12. **config_example.json** (1.0KB)
    - 配置文件示例
    - 包含所有可配置项

13. **README.md** (8.4KB) 📖
    - 完整的项目文档
    - 功能、安装、使用、自定义、故障排查

14. **QUICK_START.md** (4.9KB) 📖
    - 快速开始指南
    - 三步快速上手

15. **PROJECT_STRUCTURE.md** (7.7KB) 📖
    - 项目结构详解
    - 扩展开发指南

16. **使用说明.md** (5.2KB) 📖
    - 中文使用说明
    - 快速参考手册

17. **FILE_LIST.md** (本文件)
    - 文件清单

### 目录
- **results/** - 评估结果存储目录
- **__pycache__/** - Python缓存目录

## 📊 统计信息

- **总文件数**: 17个文件 + 1个目录
- **Python代码**: 9个文件
- **Shell脚本**: 2个文件  
- **文档**: 5个文件
- **配置**: 2个文件
- **总代码量**: ~1,800行

## 🎯 核心文件 (必需)

最小工作集 (7个文件):
1. ✅ `dataset_loader.py` - 数据加载
2. ✅ `model_inference.py` - 模型推理
3. ✅ `evaluator.py` - 评估逻辑
4. ✅ `run_eval.py` - 主程序
5. ✅ `requirements.txt` - 依赖
6. ✅ `run_eval_simple.sh` - 启动脚本
7. ✅ `README.md` - 文档

## 📚 文档文件 (推荐阅读顺序)

1. **使用说明.md** ⭐ - 最快上手,中文说明
2. **QUICK_START.md** - 快速开始指南
3. **README.md** - 完整功能文档
4. **PROJECT_STRUCTURE.md** - 深入了解架构
5. **example_usage.py** - 代码示例

## 🔧 脚本使用说明

### run_eval_simple.sh (推荐新手)
```bash
bash run_eval_simple.sh /path/to/model
```
- 使用DataParallel
- 最简单,一键运行
- 适合单机多卡

### run_eval_ddp.sh (推荐高级用户)
```bash
bash run_eval_ddp.sh /path/to/model 4
```
- 使用DistributedDataParallel
- 性能更优
- 可指定GPU数量

### test_loader.py (首次使用必运行)
```bash
python test_loader.py
```
- 验证数据集
- 检查路径配置
- 确保环境正常

## 📦 依赖包 (requirements.txt)

```
torch>=2.0.0          # PyTorch深度学习框架
transformers>=4.30.0  # HuggingFace模型库
pandas>=2.0.0         # 数据处理
numpy>=1.24.0         # 数值计算
tqdm>=4.65.0          # 进度条
pyarrow>=12.0.0       # Parquet文件支持
```

## 🎨 文件作用速查

| 需求 | 使用文件 |
|------|----------|
| 评估模型 | `run_eval_simple.sh` 或 `run_eval.py` |
| 测试数据 | `test_loader.py` |
| 生成报告 | `report_generator.py` |
| 学习用法 | `使用说明.md` 或 `QUICK_START.md` |
| API开发 | `example_usage.py` |
| 自定义功能 | `PROJECT_STRUCTURE.md` |
| 完整文档 | `README.md` |

## 💾 磁盘占用

- 代码文件: ~120KB
- Python缓存: ~20KB
- 评估结果: 取决于评估次数,每次约1-5MB

## ✅ 完整性检查

运行以下命令检查所有文件是否齐全:

```bash
cd /home/yinxuexiong/math/eval

# 检查核心文件
for f in dataset_loader.py model_inference.py evaluator.py report_generator.py run_eval.py; do
    [ -f "$f" ] && echo "✅ $f" || echo "❌ $f 缺失"
done

# 检查脚本可执行权限
for f in run_eval_simple.sh run_eval_ddp.sh; do
    [ -x "$f" ] && echo "✅ $f 可执行" || echo "⚠️  $f 不可执行"
done

# 检查文档
for f in README.md QUICK_START.md 使用说明.md; do
    [ -f "$f" ] && echo "✅ $f" || echo "❌ $f 缺失"
done

# 检查results目录
[ -d "results" ] && echo "✅ results目录存在" || echo "⚠️  results目录不存在"
```

## 🔄 更新日志

- **v1.0.0** (2023-12-12)
  - ✅ 初始版本发布
  - ✅ 支持GSM8K、MATH、IneqMath三个数据集
  - ✅ 支持多卡并行推理
  - ✅ 自动生成评估报告
  - ✅ 完整文档和示例

---

**文件总数**: 17  
**代码行数**: ~1,800  
**文档字数**: ~15,000  
**最后更新**: 2023-12-12


