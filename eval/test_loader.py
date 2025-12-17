#!/usr/bin/env python
"""
快速测试数据加载器
验证三个数据集是否能正常加载
"""

import sys
from dataset_loader import DatasetLoader


def main():
    """测试数据加载"""
    print("="*80)
    print("测试数据加载器")
    print("="*80)
    
    loader = DatasetLoader()
    
    datasets = {
        'gsm8k': '/home/yinxuexiong/math/math_datasets/gsm8k',
        'math': '/home/yinxuexiong/math/math_datasets/MATH',
        'ineqmath': '/home/yinxuexiong/math/math_datasets/IneqMath'
    }
    
    all_success = True
    
    for dataset_name, dataset_path in datasets.items():
        try:
            print(f"\n{'='*80}")
            print(f"加载数据集: {dataset_name.upper()}")
            print(f"路径: {dataset_path}")
            print(f"{'='*80}")
            
            data = loader.load_dataset(dataset_name, dataset_path)
            
            print(f"✓ 成功加载 {len(data)} 条数据")
            
            if len(data) > 0:
                print(f"\n示例数据 (第1条):")
                print(f"  ID: {data[0].get('id', 'N/A')}")
                print(f"  问题: {data[0]['problem'][:100]}...")
                print(f"  答案: {data[0].get('answer', 'N/A')}")
                
                if len(data) > 1:
                    print(f"\n示例数据 (第2条):")
                    print(f"  ID: {data[1].get('id', 'N/A')}")
                    print(f"  问题: {data[1]['problem'][:100]}...")
                    print(f"  答案: {data[1].get('answer', 'N/A')}")
            
        except Exception as e:
            print(f"✗ 加载失败: {e}")
            all_success = False
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*80}")
    if all_success:
        print("✓ 所有数据集加载成功!")
        print("="*80)
        return 0
    else:
        print("✗ 部分数据集加载失败,请检查数据路径")
        print("="*80)
        return 1


if __name__ == "__main__":
    sys.exit(main())


