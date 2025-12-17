#!/usr/bin/env python3
"""
环境检查脚本 - 验证训练环境是否正确配置
"""

import sys
import os
from pathlib import Path

def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

def check_python_packages():
    """检查必需的Python包"""
    print_section("检查Python包")
    
    required_packages = {
        'torch': '2.0.0',
        'transformers': '4.36.0',
        'datasets': '2.14.0',
        'deepspeed': '0.12.0',
        'accelerate': '0.25.0',
        'pandas': '2.0.0',
        'tensorboard': '2.14.0',
    }
    
    missing_packages = []
    
    for package, min_version in required_packages.items():
        try:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'unknown')
            print(f"✓ {package:20s} {version}")
        except ImportError:
            print(f"✗ {package:20s} 未安装")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n警告: 缺少以下包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    return True

def check_cuda():
    """检查CUDA环境"""
    print_section("检查CUDA环境")
    
    try:
        import torch
        
        cuda_available = torch.cuda.is_available()
        print(f"CUDA可用: {'✓ 是' if cuda_available else '✗ 否'}")
        
        if cuda_available:
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"cuDNN版本: {torch.backends.cudnn.version()}")
            print(f"GPU数量: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  显存: {props.total_memory / 1024**3:.1f} GB")
                print(f"  计算能力: {props.major}.{props.minor}")
            
            return True
        else:
            print("警告: 未检测到CUDA，将无法进行GPU训练")
            return False
            
    except Exception as e:
        print(f"检查CUDA时出错: {e}")
        return False

def check_paths():
    """检查必要的路径"""
    print_section("检查路径")
    
    paths = {
        "模型路径": "/home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B",
        "数据集路径": "/home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1",
        "工作目录": "/home/yinxuexiong/math/sft",
    }
    
    all_exist = True
    
    for name, path in paths.items():
        exists = Path(path).exists()
        status = "✓" if exists else "✗"
        print(f"{status} {name:15s}: {path}")
        if not exists:
            all_exist = False
    
    return all_exist

def check_model_files():
    """检查模型文件完整性"""
    print_section("检查模型文件")
    
    model_path = Path("/home/yinxuexiong/math/model/model/modelscope/hub/models/Qwen/Qwen3-8B")
    
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    
    all_exist = True
    
    for file_name in required_files:
        file_path = model_path / file_name
        exists = file_path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {file_name}")
        if not exists:
            all_exist = False
    
    # 检查模型权重文件
    safetensors_files = list(model_path.glob("*.safetensors"))
    if safetensors_files:
        print(f"✓ 找到 {len(safetensors_files)} 个模型权重文件")
    else:
        print("✗ 未找到模型权重文件")
        all_exist = False
    
    return all_exist

def check_dataset():
    """检查数据集"""
    print_section("检查数据集")
    
    dataset_path = Path("/home/yinxuexiong/math/math_datasets/Nemotron-CC-Math-v1")
    
    subsets = ["3", "4plus", "4plus_MIND"]
    
    for subset in subsets:
        subset_path = dataset_path / subset
        if subset_path.exists():
            parquet_files = list(subset_path.glob("*.parquet"))
            print(f"✓ {subset:15s}: {len(parquet_files)} 个文件")
        else:
            print(f"✗ {subset:15s}: 目录不存在")
    
    return True

def check_config_files():
    """检查配置文件"""
    print_section("检查配置文件")
    
    sft_path = Path("/home/yinxuexiong/math/sft")
    
    config_files = [
        "train.py",
        "prepare_data.py",
        "training_config.json",
        "ds_config.json",
        "requirements.txt",
        "run_prepare_data.sh",
        "run_train.sh",
    ]
    
    all_exist = True
    
    for file_name in config_files:
        file_path = sft_path / file_name
        exists = file_path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {file_name}")
        if not exists:
            all_exist = False
    
    return all_exist

def check_disk_space():
    """检查磁盘空间"""
    print_section("检查磁盘空间")
    
    try:
        import shutil
        
        sft_path = "/home/yinxuexiong/math/sft"
        total, used, free = shutil.disk_usage(sft_path)
        
        print(f"总空间: {total / 1024**3:.1f} GB")
        print(f"已使用: {used / 1024**3:.1f} GB")
        print(f"可用空间: {free / 1024**3:.1f} GB")
        
        # 训练大约需要50GB空间（模型、数据、checkpoint等）
        required_space_gb = 50
        
        if free / 1024**3 < required_space_gb:
            print(f"\n警告: 可用空间不足{required_space_gb}GB，可能影响训练")
            return False
        else:
            print(f"\n✓ 磁盘空间充足")
            return True
            
    except Exception as e:
        print(f"检查磁盘空间时出错: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("  Qwen3-8B 数学微调环境检查")
    print("="*60)
    
    results = {
        "Python包": check_python_packages(),
        "CUDA环境": check_cuda(),
        "路径": check_paths(),
        "模型文件": check_model_files(),
        "数据集": check_dataset(),
        "配置文件": check_config_files(),
        "磁盘空间": check_disk_space(),
    }
    
    print_section("检查总结")
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name:15s}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "="*60)
    
    if all_passed:
        print("✓ 所有检查通过！环境配置正确。")
        print("\n下一步:")
        print("  1. 准备数据: bash run_prepare_data.sh")
        print("  2. 启动训练: bash run_train.sh")
        print("="*60)
        return 0
    else:
        print("✗ 部分检查未通过，请修复上述问题后再开始训练。")
        print("="*60)
        return 1

if __name__ == "__main__":
    sys.exit(main())


