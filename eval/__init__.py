"""
数学模型评估系统
支持GSM8K、MATH、IneqMath数据集的多卡评估
"""

__version__ = "1.0.0"

from .dataset_loader import DatasetLoader
from .model_inference import ModelInference
from .evaluator import MathEvaluator, AnswerExtractor
from .report_generator import ReportGenerator

__all__ = [
    "DatasetLoader",
    "ModelInference",
    "MathEvaluator",
    "AnswerExtractor",
    "ReportGenerator"
]


