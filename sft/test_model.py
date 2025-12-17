#!/usr/bin/env python3
"""
模型测试脚本 - 用于测试训练好的模型
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse

def test_model(model_path, test_prompts=None):
    """
    测试模型推理能力
    
    Args:
        model_path: 模型路径
        test_prompts: 测试提示列表
    """
    print("="*60)
    print("  模型测试")
    print("="*60)
    print(f"\n加载模型: {model_path}")
    
    # 加载tokenizer和模型
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    model.eval()
    
    # 默认测试提示
    if test_prompts is None:
        test_prompts = [
            "计算 15 + 27 的结果是多少？",
            "如果一个正方形的边长是5厘米，它的面积是多少？",
            "解方程：2x + 5 = 13",
            "什么是勾股定理？",
        ]
    
    print("\n" + "="*60)
    print("  开始测试")
    print("="*60)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n测试 {i}/{len(test_prompts)}")
        print("-"*60)
        print(f"问题: {prompt}")
        print("-"*60)
        
        # 构建输入
        full_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"
        
        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # 解码
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 只显示回答部分
        if "### 回答:" in response:
            answer = response.split("### 回答:")[1].strip()
        else:
            answer = response
        
        print(f"回答: {answer}")
        print()
    
    print("="*60)
    print("  测试完成")
    print("="*60)


def interactive_test(model_path):
    """交互式测试模式"""
    print("="*60)
    print("  交互式测试模式")
    print("="*60)
    print("  输入 'quit' 或 'exit' 退出")
    print("="*60)
    print(f"\n加载模型: {model_path}")
    
    # 加载tokenizer和模型
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    model.eval()
    
    print("\n模型加载完成！")
    print("="*60)
    
    while True:
        try:
            # 获取用户输入
            prompt = input("\n你的问题: ").strip()
            
            if prompt.lower() in ['quit', 'exit', '退出', 'q']:
                print("\n再见！")
                break
            
            if not prompt:
                continue
            
            # 构建输入
            full_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"
            
            inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
            
            print("\n生成中...")
            
            # 生成
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            
            # 解码
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 只显示回答部分
            if "### 回答:" in response:
                answer = response.split("### 回答:")[1].strip()
            else:
                answer = response
            
            print(f"\n模型回答:\n{answer}")
            print("-"*60)
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="测试训练好的模型")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data_16tb_01/yinxuexiong/model/qwen3-8b-math-sft",
        help="模型路径"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互式测试模式"
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str,
        help="自定义测试提示"
    )
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_test(args.model_path)
    else:
        test_model(args.model_path, args.prompts)


if __name__ == "__main__":
    main()

