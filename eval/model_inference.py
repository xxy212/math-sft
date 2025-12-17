"""
模型推理模块
支持多卡并行推理
"""

import os
import torch
from typing import List, Dict, Any, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DataParallel, DistributedDataParallel
import torch.distributed as dist
from tqdm import tqdm


class MathDataset(Dataset):
    """数学问题数据集"""
    
    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


class ModelInference:
    """模型推理类"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_multi_gpu: bool = True,
        max_length: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_ddp: bool = False
    ):
        """
        初始化模型推理器
        
        Args:
            model_path: 模型权重目录
            device: 设备 (cuda/cpu)
            use_multi_gpu: 是否使用多GPU
            max_length: 最大生成长度
            temperature: 温度参数
            top_p: nucleus sampling参数
            use_ddp: 是否使用DistributedDataParallel
        """
        self.model_path = model_path
        self.device = device
        self.use_multi_gpu = use_multi_gpu
        self.max_length = max_length
        self.temperature = temperature
        self.top_p = top_p
        self.use_ddp = use_ddp
        
        # 加载tokenizer和模型
        print(f"从 {model_path} 加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side='left'
        )
        
        # 确保有pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        if use_ddp and dist.is_initialized():
            # DDP模式: 先加载到CPU，再移动到对应GPU
            print(f"DDP模式: 加载模型到GPU {dist.get_rank()}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
            )
            # 移动到对应的GPU
            torch.cuda.set_device(dist.get_rank())
            self.model = self.model.to(f'cuda:{dist.get_rank()}')
            
            # 用DDP包装
            print(f"使用DistributedDataParallel, Local Rank: {dist.get_rank()}")
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[dist.get_rank()],
                output_device=dist.get_rank()
            )
        else:
            # DataParallel模式或单GPU模式
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            
            if use_multi_gpu and torch.cuda.device_count() > 1:
                print(f"使用DataParallel, GPU数量: {torch.cuda.device_count()}")
                self.model = DataParallel(self.model)
        
        self.model.eval()
        print("模型加载完成!")
    
    def format_prompt(self, problem: str, problem_type: str = None) -> str:
        """
        格式化输入提示
        参考IneqMath官方方法，根据问题类型添加相应的hint prompt
        
        Args:
            problem: 问题文本
            problem_type: 问题类型 (bound, relation, 或其他)
        """
        # IneqMath专用hint prompts（参考官方solve.py）
        BOUND_HINT_PROMPT = "Task description: Please solve the problem with clear, rigorous, and logically sound steps. At the end of your response, state your answer in exactly this format: 'The answer is $C=X$', where X is your calculated numerical bound value. Example: 'The answer is $C=1$'."
        RELATION_HINT_PROMPT = "Task description: Please solve the problem with clear, rigorous, and logically sound steps. At the end of your response, state your answer in exactly this format: 'The answer is (Letter) Symbol', where Letter is one of the given options. Example: 'The answer is (A) $\\leq$'."
        
        # 根据问题类型选择hint
        if problem_type == "bound":
            task_hint = f"{BOUND_HINT_PROMPT}\n\n"
        elif problem_type == "relation":
            task_hint = f"{RELATION_HINT_PROMPT}\n\n"
        else:
            # 默认提示（用于GSM8K, MATH等）
            task_hint = "请解决以下数学问题,并给出详细的解答过程。最后请用\\boxed{{}}标注最终答案。\n\n"
        
        prompt = f"""{task_hint}Problem: {problem}

Solution:"""
        return prompt
    
    def generate(self, prompts: List[str], batch_size: int = 8) -> List[str]:
        """
        批量生成回答
        
        Args:
            prompts: 输入提示列表
            batch_size: 批次大小
            
        Returns:
            生成的回答列表
        """
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="生成中"):
            batch_prompts = prompts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            )
            
            # 移到设备
            if self.use_ddp and isinstance(self.model, DistributedDataParallel):
                # DDP模式：移动到对应的GPU
                device = f'cuda:{dist.get_rank()}'
                inputs = {k: v.to(device) for k, v in inputs.items()}
            else:
                # 非DDP模式：移动到self.device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 生成
            with torch.no_grad():
                # 处理DataParallel和DistributedDataParallel的情况
                model_to_use = self.model.module if isinstance(self.model, (DataParallel, DistributedDataParallel)) else self.model
                
                outputs = model_to_use.generate(
                    **inputs,
                    max_new_tokens=1024,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    do_sample=True if self.temperature > 0 else False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码
            for j, output in enumerate(outputs):
                # 只保留生成的新token
                input_length = inputs['input_ids'][j].shape[0]
                generated_tokens = output[input_length:]
                generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                results.append(generated_text)
        
        return results
    
    def infer_dataset(
        self,
        data: List[Dict[str, Any]],
        batch_size: int = 8,
        save_intermediate: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        对整个数据集进行推理
        
        Args:
            data: 数据集
            batch_size: 批次大小
            save_intermediate: 中间结果保存路径
            
        Returns:
            包含生成结果的数据列表
        """
        # 准备prompts，根据问题类型格式化
        prompts = []
        for item in data:
            problem_type = item.get('type', None)  # 获取问题类型（bound/relation）
            prompts.append(self.format_prompt(item['problem'], problem_type=problem_type))
        
        # 生成
        generated_texts = self.generate(prompts, batch_size=batch_size)
        
        # 组合结果
        results = []
        for item, generated_text in zip(data, generated_texts):
            result = item.copy()
            result['generated_answer'] = generated_text
            results.append(result)
        
        # 保存中间结果
        if save_intermediate:
            import json
            with open(save_intermediate, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"中间结果已保存到: {save_intermediate}")
        
        return results


def init_distributed():
    """初始化分布式训练环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank
        )
        
        torch.cuda.set_device(local_rank)
        return True
    return False


if __name__ == "__main__":
    # 简单测试
    model_path = "/path/to/your/model"
    inferencer = ModelInference(model_path, use_multi_gpu=True)
    
    test_data = [
        {"problem": "1+1等于多少?", "answer": "2", "id": "test_1"}
    ]
    
    results = inferencer.infer_dataset(test_data, batch_size=1)
    print(results)

