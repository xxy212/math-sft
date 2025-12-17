"""
数据集加载器模块
支持加载GSM8K、MATH、IneqMath三个数据集
"""

import json
import pandas as pd
from typing import List, Dict, Any
from pathlib import Path


class DatasetLoader:
    """统一的数据集加载器"""
    
    def __init__(self):
        self.supported_datasets = ['gsm8k', 'math', 'ineqmath']
    
    def load_dataset(self, dataset_name: str, dataset_path: str) -> List[Dict[str, Any]]:
        """
        加载指定数据集
        
        Args:
            dataset_name: 数据集名称 (gsm8k, math, ineqmath)
            dataset_path: 数据集路径
            
        Returns:
            统一格式的数据列表,每个元素包含 {'problem': str, 'answer': str, 'id': str}
        """
        dataset_name = dataset_name.lower()
        
        if dataset_name not in self.supported_datasets:
            raise ValueError(f"不支持的数据集: {dataset_name}. 支持的数据集: {self.supported_datasets}")
        
        if dataset_name == 'gsm8k':
            return self._load_gsm8k(dataset_path)
        elif dataset_name == 'math':
            return self._load_math(dataset_path)
        elif dataset_name == 'ineqmath':
            return self._load_ineqmath(dataset_path)
    
    def _load_gsm8k(self, dataset_path: str) -> List[Dict[str, Any]]:
        """加载GSM8K数据集 (parquet格式)"""
        parquet_file = Path(dataset_path) / "main" / "test-00000-of-00001.parquet"
        
        if not parquet_file.exists():
            raise FileNotFoundError(f"GSM8K测试文件不存在: {parquet_file}")
        
        df = pd.read_parquet(parquet_file)
        
        data = []
        for idx, row in df.iterrows():
            # 提取答案数字 (格式: #### 18)
            answer = row['answer']
            if '####' in answer:
                answer_value = answer.split('####')[-1].strip()
            else:
                answer_value = answer.strip()
            
            data.append({
                'problem': row['question'],
                'answer': answer_value,
                'id': f"gsm8k_{idx}",
                'raw_answer': row['answer']  # 保留原始答案用于参考
            })
        
        return data
    
    def _load_math(self, dataset_path: str) -> List[Dict[str, Any]]:
        """加载MATH数据集 (jsonl格式)"""
        jsonl_file = Path(dataset_path) / "test.jsonl"
        
        if not jsonl_file.exists():
            raise FileNotFoundError(f"MATH测试文件不存在: {jsonl_file}")
        
        data = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                item = json.loads(line.strip())
                data.append({
                    'problem': item['problem'],
                    'answer': item['answer'],
                    'id': item.get('unique_id', f"math_{idx}"),
                    'subject': item.get('subject', ''),
                    'level': item.get('level', 0)
                })
        
        return data
    
    def _load_ineqmath(self, dataset_path: str) -> List[Dict[str, Any]]:
        """加载IneqMath数据集 (json格式)"""
        json_file = Path(dataset_path) / "json" / "dev.json"
        
        if not json_file.exists():
            raise FileNotFoundError(f"IneqMath测试文件不存在: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            items = json.load(f)
        
        data = []
        for item in items:
            data.append({
                'problem': item['problem'],
                'answer': item.get('answer', ''),
                'id': item.get('data_id', ''),
                'type': item.get('type', ''),
                'difficulty': item.get('difficulty', '')
            })
        
        return data


def test_loader():
    """测试数据加载器"""
    loader = DatasetLoader()
    
    # 测试GSM8K
    print("加载GSM8K数据集...")
    gsm8k_data = loader.load_dataset('gsm8k', '/home/yinxuexiong/math/math_datasets/gsm8k')
    print(f"GSM8K: 加载 {len(gsm8k_data)} 条数据")
    print(f"示例: {gsm8k_data[0]}\n")
    
    # 测试MATH
    print("加载MATH数据集...")
    math_data = loader.load_dataset('math', '/home/yinxuexiong/math/math_datasets/MATH')
    print(f"MATH: 加载 {len(math_data)} 条数据")
    print(f"示例: {math_data[0]}\n")
    
    # 测试IneqMath
    print("加载IneqMath数据集...")
    ineq_data = loader.load_dataset('ineqmath', '/home/yinxuexiong/math/math_datasets/IneqMath')
    print(f"IneqMath: 加载 {len(ineq_data)} 条数据")
    print(f"示例: {ineq_data[0]}\n")


if __name__ == "__main__":
    test_loader()


