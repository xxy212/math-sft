#!/usr/bin/env python
"""
Python API使用示例
演示如何在代码中使用评估系统的各个组件
"""

from dataset_loader import DatasetLoader
from model_inference import ModelInference
from evaluator import MathEvaluator, print_evaluation_summary, save_evaluation_results
from report_generator import ReportGenerator
from pathlib import Path
import json


def example_1_basic_evaluation():
    """示例1: 基础评估流程"""
    print("\n" + "="*80)
    print("示例1: 基础评估流程")
    print("="*80 + "\n")
    
    # 1. 加载数据集
    loader = DatasetLoader()
    data = loader.load_dataset('gsm8k', '/home/yinxuexiong/math/math_datasets/gsm8k')
    
    # 只取前5个样本做测试
    data = data[:5]
    print(f"加载了 {len(data)} 条测试数据\n")
    
    # 2. 初始化模型推理器
    model_path = "/path/to/your/model"  # 替换为实际模型路径
    
    # 注意: 这里会真实加载模型,如果只是演示,可以跳过
    # inferencer = ModelInference(
    #     model_path=model_path,
    #     use_multi_gpu=True,
    #     batch_size=2
    # )
    
    # 3. 模型推理 (这里用模拟数据)
    print("模拟推理结果...\n")
    for item in data:
        item['generated_answer'] = f"The answer is {item['answer']}"  # 模拟生成
    
    # 4. 评估
    evaluator = MathEvaluator()
    results = evaluator.evaluate_dataset(data, 'gsm8k')
    
    # 5. 打印结果
    print_evaluation_summary(results)
    
    return results


def example_2_custom_prompt():
    """示例2: 自定义提示格式"""
    print("\n" + "="*80)
    print("示例2: 自定义提示格式")
    print("="*80 + "\n")
    
    class CustomInference(ModelInference):
        def format_prompt(self, problem: str) -> str:
            """自定义提示格式"""
            prompt = f"""你是一个数学专家。请仔细分析以下问题并给出详细解答。

问题: {problem}

要求:
1. 逐步分析问题
2. 展示计算过程
3. 用\\boxed{{}}标注最终答案

解答:"""
            return prompt
    
    problem = "小明有10个苹果,给了小红3个,又买了5个,现在有几个?"
    
    # 演示prompt格式
    # inferencer = CustomInference(model_path="...")
    # prompt = inferencer.format_prompt(problem)
    
    # 这里只展示格式
    from model_inference import ModelInference
    temp_inf = type('TempInf', (), {'format_prompt': lambda self, p: f"Custom: {p}"})()
    print("原始格式:")
    print(ModelInference.format_prompt(None, problem))
    print("\n自定义格式示例:")
    print(temp_inf.format_prompt(problem))


def example_3_custom_answer_extraction():
    """示例3: 自定义答案提取"""
    print("\n" + "="*80)
    print("示例3: 自定义答案提取")
    print("="*80 + "\n")
    
    from evaluator import AnswerExtractor
    
    extractor = AnswerExtractor()
    
    # 测试不同格式的答案提取
    test_cases = [
        "The answer is \\boxed{42}",
        "After calculation, we get 3.14",
        "答案是25",
        "Therefore, the result is $\\frac{1}{2}$",
        "最终答案: 100"
    ]
    
    print("测试答案提取:\n")
    for text in test_cases:
        extracted = extractor.extract_number(text)
        print(f"输入: {text}")
        print(f"提取: {extracted}\n")


def example_4_load_and_analyze_results():
    """示例4: 加载并分析已有的评估结果"""
    print("\n" + "="*80)
    print("示例4: 加载并分析已有的评估结果")
    print("="*80 + "\n")
    
    # 假设有一个已完成的评估结果
    results_dir = Path("/home/yinxuexiong/math/eval/results")
    
    if not results_dir.exists():
        print("结果目录不存在,跳过此示例")
        return
    
    # 查找最新的结果目录
    result_dirs = sorted(results_dir.glob("*/"), key=lambda x: x.stat().st_mtime, reverse=True)
    
    if not result_dirs:
        print("没有找到评估结果,跳过此示例")
        return
    
    latest_result = result_dirs[0]
    print(f"加载最新结果: {latest_result}\n")
    
    # 加载summary
    summary_file = latest_result / "summary.json"
    if summary_file.exists():
        with open(summary_file, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        
        print("评估概要:")
        print(f"  模型: {summary['model_path']}")
        print(f"  时间: {summary['timestamp']}")
        print(f"  数据集数量: {len(summary['datasets'])}\n")
        
        print("各数据集结果:")
        for dataset, result in summary['datasets'].items():
            print(f"  {dataset:15s}: {result['accuracy']*100:.2f}% ({result['correct']}/{result['total']})")


def example_5_batch_evaluation():
    """示例5: 批量评估多个模型"""
    print("\n" + "="*80)
    print("示例5: 批量评估多个模型")
    print("="*80 + "\n")
    
    # 模型列表
    models = [
        "/path/to/model1",
        "/path/to/model2",
        "/path/to/model3"
    ]
    
    print("批量评估框架示例:\n")
    print("```python")
    print("for model_path in models:")
    print("    print(f'评估模型: {model_path}')")
    print("    ")
    print("    # 加载模型")
    print("    inferencer = ModelInference(model_path)")
    print("    ")
    print("    # 评估各数据集")
    print("    for dataset_name, dataset_path in datasets.items():")
    print("        data = loader.load_dataset(dataset_name, dataset_path)")
    print("        results = inferencer.infer_dataset(data)")
    print("        eval_results = evaluator.evaluate_dataset(results)")
    print("        ")
    print("        # 保存结果")
    print("        save_results(eval_results, model_path, dataset_name)")
    print("```")


def example_6_compare_models():
    """示例6: 比较多个模型的评估结果"""
    print("\n" + "="*80)
    print("示例6: 比较多个模型的评估结果")
    print("="*80 + "\n")
    
    # 模拟多个模型的结果
    model_results = {
        "model_v1": {
            "gsm8k": 0.75,
            "math": 0.65,
            "ineqmath": 0.55
        },
        "model_v2": {
            "gsm8k": 0.82,
            "math": 0.70,
            "ineqmath": 0.60
        },
        "model_v3": {
            "gsm8k": 0.85,
            "math": 0.72,
            "ineqmath": 0.62
        }
    }
    
    print("模型对比:\n")
    print(f"{'模型':<15} {'GSM8K':<10} {'MATH':<10} {'IneqMath':<10} {'平均':<10}")
    print("-" * 60)
    
    for model, datasets in model_results.items():
        avg = sum(datasets.values()) / len(datasets)
        print(f"{model:<15} {datasets['gsm8k']*100:<10.2f} "
              f"{datasets['math']*100:<10.2f} {datasets['ineqmath']*100:<10.2f} "
              f"{avg*100:<10.2f}")


def main():
    """运行所有示例"""
    print("\n" + "="*80)
    print("评估系统 Python API 使用示例")
    print("="*80)
    
    examples = [
        ("基础评估流程", example_1_basic_evaluation),
        ("自定义提示格式", example_2_custom_prompt),
        ("自定义答案提取", example_3_custom_answer_extraction),
        ("加载并分析结果", example_4_load_and_analyze_results),
        ("批量评估", example_5_batch_evaluation),
        ("模型对比", example_6_compare_models)
    ]
    
    for i, (name, func) in enumerate(examples, 1):
        try:
            func()
        except Exception as e:
            print(f"\n示例 {i} 执行出错: {e}")
            import traceback
            traceback.print_exc()
        
        if i < len(examples):
            input("\n按回车继续下一个示例...")


if __name__ == "__main__":
    main()


