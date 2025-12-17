"""
主评估脚本
支持对GSM8K、MATH、IneqMath三个数据集进行多卡评估
"""

import os
import argparse
import json
import torch
import torch.distributed as dist
from datetime import datetime
from pathlib import Path

from dataset_loader import DatasetLoader
from model_inference import ModelInference, init_distributed
from evaluator import MathEvaluator, save_evaluation_results, print_evaluation_summary


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="数学模型评估工具")
    
    # 模型相关
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型权重目录路径"
    )
    
    # 数据集相关
    parser.add_argument(
        "--datasets",
        type=str,
        nargs='+',
        default=['gsm8k', 'math', 'ineqmath'],
        help="要评估的数据集列表 (gsm8k, math, ineqmath)"
    )
    
    parser.add_argument(
        "--gsm8k_path",
        type=str,
        default="/home/yinxuexiong/math/math_datasets/gsm8k",
        help="GSM8K数据集路径"
    )
    
    parser.add_argument(
        "--math_path",
        type=str,
        default="/home/yinxuexiong/math/math_datasets/MATH",
        help="MATH数据集路径"
    )
    
    parser.add_argument(
        "--ineqmath_path",
        type=str,
        default="/home/yinxuexiong/math/math_datasets/IneqMath",
        help="IneqMath数据集路径"
    )
    
    # 推理相关
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="批次大小"
    )
    
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="最大输入长度"
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="生成温度"
    )
    
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="nucleus sampling参数"
    )
    
    parser.add_argument(
        "--use_multi_gpu",
        action="store_true",
        default=True,
        help="是否使用多GPU"
    )
    
    parser.add_argument(
        "--use_ddp",
        action="store_true",
        help="是否使用DistributedDataParallel"
    )
    
    # 输出相关
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/yinxuexiong/math/eval/results",
        help="评估结果输出目录"
    )
    
    parser.add_argument(
        "--save_intermediate",
        action="store_true",
        help="是否保存中间生成结果"
    )
    
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="每个数据集最大评估样本数 (用于快速测试)"
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 初始化分布式(如果需要)
    if args.use_ddp:
        is_distributed = init_distributed()
        if not is_distributed:
            print("警告: 未能初始化分布式环境,将使用DataParallel")
            args.use_ddp = False
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(args.model_path).name
    output_dir = Path(args.output_dir) / f"{model_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 只在rank 0或非DDP模式打印
    if not args.use_ddp or not dist.is_initialized() or dist.get_rank() == 0:
        print(f"\n{'='*80}")
        print(f"开始评估模型: {args.model_path}")
        print(f"输出目录: {output_dir}")
        print(f"评估数据集: {', '.join(args.datasets)}")
        print(f"使用多GPU: {args.use_multi_gpu}")
        if args.use_multi_gpu:
            if args.use_ddp and dist.is_initialized():
                print(f"使用DDP, World Size: {dist.get_world_size()}")
            else:
                print(f"可用GPU数量: {torch.cuda.device_count()}")
        print(f"{'='*80}\n")
    
    # 初始化组件
    loader = DatasetLoader()
    evaluator = MathEvaluator()
    
    # 加载模型
    inferencer = ModelInference(
        model_path=args.model_path,
        use_multi_gpu=args.use_multi_gpu,
        max_length=args.max_length,
        temperature=args.temperature,
        top_p=args.top_p,
        use_ddp=args.use_ddp
    )
    
    # 数据集路径映射
    dataset_paths = {
        'gsm8k': args.gsm8k_path,
        'math': args.math_path,
        'ineqmath': args.ineqmath_path
    }
    
    # 汇总结果
    all_results = {}
    
    # 对每个数据集进行评估
    for dataset_name in args.datasets:
        dataset_name_lower = dataset_name.lower()
        
        if dataset_name_lower not in dataset_paths:
            if not (args.use_ddp and dist.is_initialized()) or dist.get_rank() == 0:
                print(f"警告: 未知的数据集 {dataset_name}, 跳过")
            continue
        
        # 只在rank 0打印
        if not args.use_ddp or not dist.is_initialized() or dist.get_rank() == 0:
            print(f"\n{'='*80}")
            print(f"评估数据集: {dataset_name}")
            print(f"{'='*80}\n")
        
        try:
            # 1. 加载数据集
            if args.use_ddp and dist.is_initialized():
                # DDP模式：只在rank 0打印
                if dist.get_rank() == 0:
                    print(f"[1/4] 加载数据集...")
            else:
                print(f"[1/4] 加载数据集...")
                
            data = loader.load_dataset(dataset_name_lower, dataset_paths[dataset_name_lower])
            
            # 限制样本数(用于测试)
            if args.max_samples:
                data = data[:args.max_samples]
            
            total_samples = len(data)
            
            # DDP模式：数据分片
            if args.use_ddp and dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                # 每个rank处理一部分数据
                data = [data[i] for i in range(len(data)) if i % world_size == rank]
                if rank == 0:
                    print(f"  总样本数: {total_samples}, 每个rank处理: ~{len(data)} 条\n")
            else:
                print(f"  加载了 {len(data)} 条数据\n")
            
            # 2. 模型推理
            if args.use_ddp and dist.is_initialized() and dist.get_rank() == 0:
                print(f"[2/4] 模型推理...")
            elif not args.use_ddp or not dist.is_initialized():
                print(f"[2/4] 模型推理...")
                
            intermediate_path = None
            if args.save_intermediate:
                if args.use_ddp and dist.is_initialized():
                    # DDP模式：每个rank保存自己的结果
                    intermediate_path = output_dir / f"{dataset_name_lower}_generated_rank{dist.get_rank()}.json"
                else:
                    intermediate_path = output_dir / f"{dataset_name_lower}_generated.json"
            
            infer_results = inferencer.infer_dataset(
                data,
                batch_size=args.batch_size,
                save_intermediate=intermediate_path
            )
            
            # 3. 评估
            if args.use_ddp and dist.is_initialized() and dist.get_rank() == 0:
                print(f"\n[3/4] 评估结果...")
            elif not args.use_ddp or not dist.is_initialized():
                print(f"\n[3/4] 评估结果...")
                
            eval_results = evaluator.evaluate_dataset(infer_results, dataset_name_lower)
            
            # DDP模式：收集所有rank的结果
            if args.use_ddp and dist.is_initialized():
                import torch.distributed as dist_module
                
                # 收集所有rank的correct和total
                correct_tensor = torch.tensor([eval_results['correct']], dtype=torch.long).cuda()
                total_tensor = torch.tensor([eval_results['total']], dtype=torch.long).cuda()
                
                # 汇总
                dist_module.all_reduce(correct_tensor, op=dist_module.ReduceOp.SUM)
                dist_module.all_reduce(total_tensor, op=dist_module.ReduceOp.SUM)
                
                # 更新结果（所有rank都有相同的结果）
                eval_results['correct'] = correct_tensor.item()
                eval_results['total'] = total_tensor.item()
                eval_results['accuracy'] = eval_results['correct'] / eval_results['total'] if eval_results['total'] > 0 else 0
                
                # 只在rank 0保存和打印
                if dist.get_rank() == 0:
                    print(f"\n[4/4] 保存结果...")
                    result_path = output_dir / f"{dataset_name_lower}_eval_results.json"
                    # 保存合并后的总结果
                    save_evaluation_results(eval_results, result_path)
                    
                    # 打印摘要
                    print_evaluation_summary(eval_results)
                    
                    # 记录到汇总
                    all_results[dataset_name_lower] = {
                        'total': eval_results['total'],
                        'correct': eval_results['correct'],
                        'accuracy': eval_results['accuracy']
                    }
            else:
                # 非DDP模式：正常保存
                print(f"\n[4/4] 保存结果...")
                result_path = output_dir / f"{dataset_name_lower}_eval_results.json"
                save_evaluation_results(eval_results, result_path)
                
                # 打印摘要
                print_evaluation_summary(eval_results)
                
                # 记录到汇总
                all_results[dataset_name_lower] = {
                    'total': eval_results['total'],
                    'correct': eval_results['correct'],
                    'accuracy': eval_results['accuracy']
                }
            
        except Exception as e:
            print(f"评估 {dataset_name} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 保存汇总结果（只在rank 0保存和打印）
    if not args.use_ddp or not dist.is_initialized() or dist.get_rank() == 0:
        summary = {
            'model_path': args.model_path,
            'timestamp': timestamp,
            'datasets': all_results,
            'config': {
                'batch_size': args.batch_size,
                'max_length': args.max_length,
                'temperature': args.temperature,
                'top_p': args.top_p,
                'use_multi_gpu': args.use_multi_gpu,
                'use_ddp': args.use_ddp,
                'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
            }
        }
        
        summary_path = output_dir / "summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        # 打印最终汇总
        print("\n" + "="*80)
        print("评估完成! 最终结果汇总")
        print("="*80)
        for dataset_name, result in all_results.items():
            print(f"{dataset_name:15s}: {result['correct']:4d}/{result['total']:4d} = {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
        print("="*80)
        print(f"\n所有结果已保存到: {output_dir}")
        print(f"汇总文件: {summary_path}\n")


if __name__ == "__main__":
    main()


