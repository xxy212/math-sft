"""
评估模块
包含答案提取和评估逻辑
参考IneqMath官方评估方法: /home/yinxuexiong/math/ineqmath/models/utils/compute_score.py
"""

import re
import json
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
import numpy as np


# IneqMath relation类型的选项
INEQMATH_CHOICES_DICT = {
    "A": "(A) $\\leq$", 
    "B": "(B) $\\geq$", 
    "C": "(C) $=$", 
    "D": "(D) $<$",
    "E": "(E) $>$",
    "F": "(F) None of the above",
}
INEQMATH_CHOICES = list(INEQMATH_CHOICES_DICT.values())


class AnswerExtractor:
    """答案提取器"""
    
    @staticmethod
    def extract_boxed_answer(text: str) -> str:
        """
        从文本中提取\\boxed{}中的答案
        """
        # 匹配 \boxed{...}
        pattern = r'\\boxed\{([^}]*)\}'
        matches = re.findall(pattern, text)
        
        if matches:
            return matches[-1].strip()  # 返回最后一个匹配
        
        return ""
    
    @staticmethod
    def extract_number(text: str) -> str:
        """
        从文本中提取数字答案
        用于GSM8K等数值型问题
        """
        # 先尝试提取boxed答案
        boxed = AnswerExtractor.extract_boxed_answer(text)
        if boxed:
            text = boxed
        
        # 提取数字 (支持小数、负数、分数等)
        # 优先匹配最后出现的数字
        patterns = [
            r'答案是[:\s]*([+-]?\d+\.?\d*)',  # 中文
            r'[Aa]nswer[:\s]*([+-]?\d+\.?\d*)',  # 英文
            r'=\s*([+-]?\d+\.?\d*)\s*$',  # 等号后的数字
            r'([+-]?\d+\.?\d*)\s*$'  # 末尾的数字
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1].strip()
        
        # 如果没有匹配,尝试找文本中所有数字,返回最后一个
        numbers = re.findall(r'([+-]?\d+\.?\d*)', text)
        if numbers:
            return numbers[-1].strip()
        
        return text.strip()
    
    @staticmethod
    def normalize_answer(answer: str) -> str:
        """
        标准化答案格式
        """
        answer = answer.strip()
        
        # 移除LaTeX命令
        answer = re.sub(r'\\text\{([^}]*)\}', r'\1', answer)
        answer = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', answer)
        answer = re.sub(r'\\mathbf\{([^}]*)\}', r'\1', answer)
        
        # 移除多余的空格
        answer = ' '.join(answer.split())
        
        # 移除美元符号
        answer = answer.replace('$', '')
        
        return answer
    
    @staticmethod
    def locate_answer(prediction: str) -> str:
        """
        定位包含答案的句子
        参考IneqMath官方方法
        """
        if not prediction or prediction.strip() == "":
            return ""
        
        try:
            prediction = prediction.strip() if prediction else ""
        except:
            return ""
        
        if prediction is None or prediction == "":
            return ""
        
        # Case 1: 查找包含"answer is"的句子
        trigger_phrases = ["final answer is", "answer is", "final answer"]
        prediction_lower = prediction.lower()
        
        for phrase in trigger_phrases:
            idx = prediction_lower.rfind(phrase)
            if idx != -1:
                extraction = prediction[idx:].strip()
                # 只标准化空格，保留所有LaTeX命令和$符号
                extraction = re.sub(r'\s+', ' ', extraction).strip()
                return extraction
        
        # Case 2: 返回最后三行（可能包含答案）
        sentences = prediction.split("\n")
        matched = sentences[-3:]
        return "\n".join(matched)
    
    @staticmethod
    def extract_bound_answer(answer_sentence: str, use_quick_extraction: bool = True) -> str:
        """
        提取bound类型的答案（常数C的值）
        参考IneqMath官方方法
        """
        if not answer_sentence:
            return ""
        
        answer_sentence = answer_sentence.strip()
        
        # Quick extraction: 从$$符号中提取
        if use_quick_extraction:
            # 匹配 $...$ 或 $\boxed{...}$
            pattern = r'\$([^$]*?)\$'
            matches = re.findall(pattern, answer_sentence)
            if matches:
                match_str = matches[-1].strip()  # 取最后一个匹配
                # 移除\boxed{}包装
                if match_str.startswith("\\boxed{") and match_str.endswith("}"):
                    match_str = match_str[7:-1].strip()
                # 提取C=...部分（支持LaTeX表达式）
                c_pattern = r'C\s*=\s*(.+)'
                c_match = re.search(c_pattern, match_str, re.IGNORECASE)
                if c_match:
                    extracted = c_match.group(1).strip()
                    # 如果提取的内容包含完整的LaTeX表达式，返回它
                    if '\\frac' in extracted or '\\sqrt' in extracted or extracted.count('{') > 0:
                        return extracted
                    return extracted
        
        # 尝试从文本中提取C=...（支持LaTeX）
        c_patterns = [
            r'C\s*=\s*\\frac\{([^}]+)\}\{([^}]+)\}',  # C=\frac{num}{den}
            r'C\s*=\s*\\sqrt\{([^}]+)\}',  # C=\sqrt{...}
            r'C\s*=\s*\\sqrt\[(\d+)\]\{([^}]+)\}',  # C=\sqrt[n]{...}
            r'C\s*=\s*\$([^$]+)\$',  # C=$...$
            r'C\s*=\s*([^\s,;.]+)',  # C=value (简单值)
            r'C\s*=\s*([+-]?\d+\.?\d*)',  # C=number
        ]
        
        for pattern in c_patterns:
            match = re.search(pattern, answer_sentence, re.IGNORECASE | re.DOTALL)
            if match:
                if len(match.groups()) == 2:  # 分数或n次根情况
                    if '\\sqrt' in pattern:
                        return f"\\sqrt[{match.group(1)}]{{{match.group(2)}}}"
                    return f"\\frac{{{match.group(1)}}}{{{match.group(2)}}}"
                extracted = match.group(1).strip()
                # 移除可能的$符号
                extracted = extracted.strip('$')
                return extracted
        
        # 尝试从boxed中提取
        boxed = AnswerExtractor.extract_boxed_answer(answer_sentence)
        if boxed:
            # 检查是否包含C=
            c_match = re.search(r'C\s*=\s*(.+)', boxed, re.IGNORECASE)
            if c_match:
                return c_match.group(1).strip()
            return boxed
        
        return ""
    
    @staticmethod
    def extract_relation_answer(answer_sentence: str) -> str:
        """
        提取relation类型的答案（选项A-F）
        参考IneqMath官方方法
        """
        if not answer_sentence:
            return ""
        
        answer_sentence = re.sub(r'\s+', ' ', answer_sentence).strip()
        
        # 查找完整选项格式
        for choice in INEQMATH_CHOICES:
            if choice in answer_sentence:
                return choice
        
        # 快速提取：查找选项字母或符号
        if any(match in answer_sentence for match in ["(A)", "leq", "≤", "\\leq"]):
            return INEQMATH_CHOICES_DICT["A"]
        elif any(match in answer_sentence for match in ["(B)", "geq", "≥", "\\geq"]):
            return INEQMATH_CHOICES_DICT["B"]
        elif any(match in answer_sentence for match in ["(C)", "=", "等于"]):
            return INEQMATH_CHOICES_DICT["C"]
        elif any(match in answer_sentence for match in ["(D)", "<", "小于"]):
            return INEQMATH_CHOICES_DICT["D"]
        elif any(match in answer_sentence for match in ["(E)", ">", "大于"]):
            return INEQMATH_CHOICES_DICT["E"]
        elif any(match in answer_sentence for match in ["(F)", "none", "None", "以上都不是"]):
            return INEQMATH_CHOICES_DICT["F"]
        
        # 尝试提取选项字母
        letter_pattern = r'\(([A-F])\)'
        letter_match = re.search(letter_pattern, answer_sentence, re.IGNORECASE)
        if letter_match:
            letter = letter_match.group(1).upper()
            if letter in INEQMATH_CHOICES_DICT:
                return INEQMATH_CHOICES_DICT[letter]
        
        return ""
    
    @staticmethod
    def verify_bound_answer(ground_truth: str, prediction: str) -> bool:
        """
        验证bound类型答案是否等价
        简化版本，不使用LLM
        """
        def clean_answer(answer: str) -> str:
            """清理答案格式"""
            answer = answer.strip()
            # 移除$符号
            answer = answer.replace("$", "")
            # 移除多余空格
            answer = re.sub(r'\s+', '', answer)
            return answer
        
        gt_clean = clean_answer(ground_truth)
        pred_clean = clean_answer(prediction)
        
        # 完全匹配
        if gt_clean == pred_clean:
            return True
        
        # 提取C=后面的值
        def extract_c_value(text: str) -> str:
            c_match = re.search(r'C\s*=\s*(.+)', text, re.IGNORECASE)
            if c_match:
                return clean_answer(c_match.group(1))
            return clean_answer(text)
        
        gt_value = extract_c_value(gt_clean)
        pred_value = extract_c_value(pred_clean)
        
        if gt_value == pred_value:
            return True
        
        # 尝试数值比较（对于简单数值）
        try:
            # 移除LaTeX命令，尝试提取数值
            def extract_number(text: str) -> Optional[float]:
                # 移除LaTeX命令
                text = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', text)
                text = text.replace('$', '').replace(' ', '')
                # 尝试匹配分数
                frac_match = re.search(r'\\frac\{([^}]+)\}\{([^}]+)\}', text)
                if frac_match:
                    num = float(frac_match.group(1))
                    den = float(frac_match.group(2))
                    return num / den
                # 尝试匹配简单数字
                num_match = re.search(r'([+-]?\d+\.?\d*)', text)
                if num_match:
                    return float(num_match.group(1))
                return None
            
            gt_num = extract_number(gt_value)
            pred_num = extract_number(pred_value)
            
            if gt_num is not None and pred_num is not None:
                return abs(gt_num - pred_num) < 1e-6
        except:
            pass
        
        return False
    
    @staticmethod
    def verify_relation_answer(ground_truth: str, prediction: str) -> bool:
        """
        验证relation类型答案是否正确
        """
        if not prediction or prediction not in INEQMATH_CHOICES:
            return False
        
        return ground_truth == prediction


class MathEvaluator:
    """数学问题评估器"""
    
    def __init__(self):
        self.extractor = AnswerExtractor()
    
    def evaluate_single(
        self,
        generated_answer: str,
        ground_truth: str,
        problem_type: str = "general",
        ineqmath_type: Optional[str] = None
    ) -> Tuple[bool, str, str]:
        """
        评估单个答案
        
        Args:
            generated_answer: 生成的答案文本
            ground_truth: 标准答案
            problem_type: 问题类型 (general, numeric, ineqmath)
            ineqmath_type: IneqMath问题类型 (bound, relation)
            
        Returns:
            (是否正确, 提取的答案, 标准化的标准答案)
        """
        # IneqMath特殊处理
        if problem_type == "ineqmath" and ineqmath_type:
            return self._evaluate_ineqmath_single(
                generated_answer, ground_truth, ineqmath_type
            )
        
        # 原有逻辑（GSM8K, MATH等）
        if problem_type == "numeric":
            extracted = self.extractor.extract_number(generated_answer)
        else:
            extracted = self.extractor.extract_boxed_answer(generated_answer)
            if not extracted:
                extracted = self.extractor.extract_number(generated_answer)
        
        # 标准化
        extracted_norm = self.extractor.normalize_answer(extracted)
        gt_norm = self.extractor.normalize_answer(ground_truth)
        
        # 比较
        is_correct = self._compare_answers(extracted_norm, gt_norm)
        
        return is_correct, extracted, gt_norm
    
    def _evaluate_ineqmath_single(
        self,
        generated_answer: str,
        ground_truth: str,
        ineqmath_type: str
    ) -> Tuple[bool, str, str]:
        """
        评估IneqMath单个答案
        
        Args:
            generated_answer: 生成的答案文本
            ground_truth: 标准答案
            ineqmath_type: 类型 (bound, relation)
            
        Returns:
            (是否正确, 提取的答案, 标准化的标准答案)
        """
        # 定位答案句子
        answer_sentence = self.extractor.locate_answer(generated_answer)
        
        if not answer_sentence:
            return False, "", ground_truth
        
        # 根据类型提取答案
        if ineqmath_type == "bound":
            extracted = self.extractor.extract_bound_answer(answer_sentence)
            is_correct = self.extractor.verify_bound_answer(ground_truth, extracted)
        elif ineqmath_type == "relation":
            extracted = self.extractor.extract_relation_answer(answer_sentence)
            is_correct = self.extractor.verify_relation_answer(ground_truth, extracted)
        else:
            # 未知类型，使用默认方法
            extracted = self.extractor.extract_boxed_answer(answer_sentence)
            if not extracted:
                extracted = answer_sentence
            is_correct = False
        
        return is_correct, extracted, ground_truth
    
    def _compare_answers(self, answer1: str, answer2: str) -> bool:
        """
        比较两个答案是否相等
        """
        # 完全匹配
        if answer1 == answer2:
            return True
        
        # 尝试数值比较
        try:
            num1 = float(answer1.replace(',', ''))
            num2 = float(answer2.replace(',', ''))
            return abs(num1 - num2) < 1e-6
        except:
            pass
        
        # 尝试分数比较
        try:
            if '/' in answer1 and '/' in answer2:
                parts1 = answer1.split('/')
                parts2 = answer2.split('/')
                if len(parts1) == 2 and len(parts2) == 2:
                    val1 = float(parts1[0]) / float(parts1[1])
                    val2 = float(parts2[0]) / float(parts2[1])
                    return abs(val1 - val2) < 1e-6
        except:
            pass
        
        # 忽略大小写比较
        if answer1.lower() == answer2.lower():
            return True
        
        return False
    
    def evaluate_dataset(
        self,
        results: List[Dict[str, Any]],
        dataset_name: str = "general"
    ) -> Dict[str, Any]:
        """
        评估整个数据集
        
        Args:
            results: 包含生成结果的数据列表
            dataset_name: 数据集名称
            
        Returns:
            评估结果字典
        """
        total = len(results)
        correct = 0
        
        # 确定问题类型
        dataset_lower = dataset_name.lower()
        if dataset_lower == "gsm8k":
            problem_type = "numeric"
        elif dataset_lower == "ineqmath":
            problem_type = "ineqmath"
        else:
            problem_type = "general"
        
        detailed_results = []
        
        # 统计bound和relation类型的准确率
        bound_stats = {'total': 0, 'correct': 0}
        relation_stats = {'total': 0, 'correct': 0}
        
        for item in results:
            generated = item.get('generated_answer', '')
            ground_truth = item.get('answer', '')
            
            # IneqMath需要获取问题类型
            ineqmath_type = None
            if problem_type == "ineqmath":
                ineqmath_type = item.get('type', '')  # bound 或 relation
            
            is_correct, extracted, gt_norm = self.evaluate_single(
                generated,
                ground_truth,
                problem_type,
                ineqmath_type=ineqmath_type
            )
            
            if is_correct:
                correct += 1
            
            # 统计bound和relation
            if problem_type == "ineqmath" and ineqmath_type:
                if ineqmath_type == "bound":
                    bound_stats['total'] += 1
                    if is_correct:
                        bound_stats['correct'] += 1
                elif ineqmath_type == "relation":
                    relation_stats['total'] += 1
                    if is_correct:
                        relation_stats['correct'] += 1
            
            detailed_results.append({
                'id': item.get('id', ''),
                'problem': item.get('problem', ''),
                'ground_truth': ground_truth,
                'generated_answer': generated,
                'extracted_answer': extracted,
                'normalized_gt': gt_norm,
                'is_correct': is_correct
            })
        
        accuracy = correct / total if total > 0 else 0
        
        # 统计信息
        eval_results = {
            'dataset': dataset_name,
            'total': total,
            'correct': correct,
            'accuracy': accuracy,
            'detailed_results': detailed_results
        }
        
        # IneqMath类型统计
        if problem_type == "ineqmath":
            if bound_stats['total'] > 0:
                eval_results['bound_stats'] = {
                    'total': bound_stats['total'],
                    'correct': bound_stats['correct'],
                    'accuracy': bound_stats['correct'] / bound_stats['total']
                }
            if relation_stats['total'] > 0:
                eval_results['relation_stats'] = {
                    'total': relation_stats['total'],
                    'correct': relation_stats['correct'],
                    'accuracy': relation_stats['correct'] / relation_stats['total']
                }
        
        # 如果有额外的元数据,进行细分统计
        if results and 'subject' in results[0]:
            subject_stats = self._compute_subject_stats(detailed_results, results, 'subject')
            eval_results['subject_stats'] = subject_stats
        
        if results and 'level' in results[0]:
            level_stats = self._compute_subject_stats(detailed_results, results, 'level')
            eval_results['level_stats'] = level_stats
        
        return eval_results
    
    def _compute_subject_stats(
        self,
        detailed_results: List[Dict],
        original_results: List[Dict],
        key: str
    ) -> Dict[str, Dict[str, float]]:
        """计算按类别的统计信息"""
        stats = defaultdict(lambda: {'total': 0, 'correct': 0})
        
        for detail, original in zip(detailed_results, original_results):
            category = original.get(key, 'unknown')
            stats[category]['total'] += 1
            if detail['is_correct']:
                stats[category]['correct'] += 1
        
        # 计算准确率
        for category in stats:
            total = stats[category]['total']
            correct = stats[category]['correct']
            stats[category]['accuracy'] = correct / total if total > 0 else 0
        
        return dict(stats)


def save_evaluation_results(results: Dict[str, Any], output_path: str):
    """保存评估结果"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"评估结果已保存到: {output_path}")


def print_evaluation_summary(results: Dict[str, Any]):
    """打印评估摘要"""
    print("\n" + "="*60)
    print(f"数据集: {results['dataset']}")
    print("="*60)
    print(f"总样本数: {results['total']}")
    print(f"正确数: {results['correct']}")
    print(f"准确率: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    
    # IneqMath类型统计
    if 'bound_stats' in results:
        print("\nBound类型统计:")
        print("-"*60)
        stats = results['bound_stats']
        print(f"  Bound: {stats['correct']:4d}/{stats['total']:4d} = {stats['accuracy']:.4f} ({stats['accuracy']*100:.2f}%)")
    
    if 'relation_stats' in results:
        print("\nRelation类型统计:")
        print("-"*60)
        stats = results['relation_stats']
        print(f"  Relation: {stats['correct']:4d}/{stats['total']:4d} = {stats['accuracy']:.4f} ({stats['accuracy']*100:.2f}%)")
    
    # 打印subject统计
    if 'subject_stats' in results:
        print("\n按主题统计:")
        print("-"*60)
        for subject, stats in sorted(results['subject_stats'].items()):
            print(f"  {subject:20s}: {stats['correct']:4d}/{stats['total']:4d} = {stats['accuracy']:.4f}")
    
    # 打印level统计
    if 'level_stats' in results:
        print("\n按难度统计:")
        print("-"*60)
        for level, stats in sorted(results['level_stats'].items()):
            # level可能是整数或字符串，统一转换为字符串
            level_str = str(level)
            print(f"  Level {level_str:15s}: {stats['correct']:4d}/{stats['total']:4d} = {stats['accuracy']:.4f}")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    # 测试评估器
    evaluator = MathEvaluator()
    
    # 测试数据
    test_results = [
        {
            'id': '1',
            'problem': '1+1=?',
            'answer': '2',
            'generated_answer': 'The answer is \\boxed{2}'
        },
        {
            'id': '2',
            'problem': '2+2=?',
            'answer': '4',
            'generated_answer': 'Let me calculate: 2+2 = 4. So the answer is 4.'
        }
    ]
    
    results = evaluator.evaluate_dataset(test_results, 'test')
    print_evaluation_summary(results)


