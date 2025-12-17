"""
评估报告生成器
生成HTML格式的详细评估报告
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime


class ReportGenerator:
    """评估报告生成器"""
    
    def __init__(self, results_dir: str):
        """
        初始化报告生成器
        
        Args:
            results_dir: 评估结果目录
        """
        self.results_dir = Path(results_dir)
        
    def load_results(self) -> Dict[str, Any]:
        """加载所有评估结果"""
        summary_file = self.results_dir / "summary.json"
        
        if not summary_file.exists():
            raise FileNotFoundError(f"未找到汇总文件: {summary_file}")
        
        with open(summary_file, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        
        # 加载各数据集的详细结果
        detailed_results = {}
        for dataset_name in summary['datasets'].keys():
            result_file = self.results_dir / f"{dataset_name}_eval_results.json"
            if result_file.exists():
                with open(result_file, 'r', encoding='utf-8') as f:
                    detailed_results[dataset_name] = json.load(f)
        
        return summary, detailed_results
    
    def generate_html_report(self, output_path: str = None):
        """
        生成HTML格式的评估报告
        
        Args:
            output_path: 输出路径,如果为None则保存到results_dir/report.html
        """
        if output_path is None:
            output_path = self.results_dir / "report.html"
        
        summary, detailed_results = self.load_results()
        
        html = self._generate_html(summary, detailed_results)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"HTML报告已生成: {output_path}")
        return output_path
    
    def _generate_html(self, summary: Dict, detailed_results: Dict) -> str:
        """生成HTML内容"""
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>模型评估报告</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-left: 4px solid #4CAF50;
            padding-left: 10px;
        }}
        h3 {{
            color: #666;
            margin-top: 20px;
        }}
        .summary {{
            background-color: #f9f9f9;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
        }}
        .metric-label {{
            color: #777;
            font-size: 14px;
        }}
        .metric-value {{
            color: #333;
            font-size: 24px;
            font-weight: bold;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .correct {{
            color: #4CAF50;
            font-weight: bold;
        }}
        .incorrect {{
            color: #f44336;
            font-weight: bold;
        }}
        .config {{
            background-color: #e8f5e9;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        .config-item {{
            margin: 5px 0;
        }}
        .progress-bar {{
            width: 100%;
            height: 30px;
            background-color: #f0f0f0;
            border-radius: 15px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            background-color: #4CAF50;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            transition: width 0.3s ease;
        }}
        .dataset-card {{
            background-color: #fff;
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 模型评估报告</h1>
        
        <div class="summary">
            <h2>📊 基本信息</h2>
            <div class="config">
                <div class="config-item"><strong>模型路径:</strong> {summary['model_path']}</div>
                <div class="config-item"><strong>评估时间:</strong> {summary['timestamp']}</div>
                <div class="config-item"><strong>GPU数量:</strong> {summary['config']['gpu_count']}</div>
                <div class="config-item"><strong>批次大小:</strong> {summary['config']['batch_size']}</div>
                <div class="config-item"><strong>温度:</strong> {summary['config']['temperature']}</div>
                <div class="config-item"><strong>Top-p:</strong> {summary['config']['top_p']}</div>
            </div>
        </div>
        
        <h2>📈 总体结果</h2>
        <div class="summary">
"""
        
        # 添加每个数据集的总体结果
        for dataset_name, result in summary['datasets'].items():
            accuracy_percent = result['accuracy'] * 100
            html += f"""
            <div class="dataset-card">
                <h3>{dataset_name.upper()}</h3>
                <div class="metric">
                    <div class="metric-label">总样本数</div>
                    <div class="metric-value">{result['total']}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">正确数</div>
                    <div class="metric-value">{result['correct']}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">准确率</div>
                    <div class="metric-value">{accuracy_percent:.2f}%</div>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill" style="width: {accuracy_percent}%">
                        {accuracy_percent:.2f}%
                    </div>
                </div>
            </div>
"""
        
        html += """
        </div>
"""
        
        # 添加详细结果
        for dataset_name, dataset_results in detailed_results.items():
            html += f"""
        <h2>📝 {dataset_name.upper()} 详细结果</h2>
"""
            
            # 如果有subject统计
            if 'subject_stats' in dataset_results:
                html += """
        <h3>按主题统计</h3>
        <table>
            <tr>
                <th>主题</th>
                <th>总数</th>
                <th>正确数</th>
                <th>准确率</th>
            </tr>
"""
                for subject, stats in sorted(dataset_results['subject_stats'].items()):
                    accuracy_percent = stats['accuracy'] * 100
                    html += f"""
            <tr>
                <td>{subject}</td>
                <td>{stats['total']}</td>
                <td>{stats['correct']}</td>
                <td>{accuracy_percent:.2f}%</td>
            </tr>
"""
                html += """
        </table>
"""
            
            # 如果有level统计
            if 'level_stats' in dataset_results:
                html += """
        <h3>按难度统计</h3>
        <table>
            <tr>
                <th>难度</th>
                <th>总数</th>
                <th>正确数</th>
                <th>准确率</th>
            </tr>
"""
                for level, stats in sorted(dataset_results['level_stats'].items()):
                    accuracy_percent = stats['accuracy'] * 100
                    html += f"""
            <tr>
                <td>Level {level}</td>
                <td>{stats['total']}</td>
                <td>{stats['correct']}</td>
                <td>{accuracy_percent:.2f}%</td>
            </tr>
"""
                html += """
        </table>
"""
            
            # 错误样例分析
            incorrect_samples = [
                r for r in dataset_results['detailed_results'] 
                if not r['is_correct']
            ]
            
            if incorrect_samples:
                html += f"""
        <h3>错误样例 (前10个)</h3>
        <table>
            <tr>
                <th>ID</th>
                <th>问题</th>
                <th>标准答案</th>
                <th>模型答案</th>
            </tr>
"""
                for sample in incorrect_samples[:10]:
                    problem_short = sample['problem'][:100] + '...' if len(sample['problem']) > 100 else sample['problem']
                    generated_short = sample['extracted_answer'][:50] + '...' if len(sample['extracted_answer']) > 50 else sample['extracted_answer']
                    html += f"""
            <tr>
                <td>{sample['id']}</td>
                <td>{problem_short}</td>
                <td>{sample['normalized_gt']}</td>
                <td class="incorrect">{generated_short}</td>
            </tr>
"""
                html += """
        </table>
"""
        
        # 结束HTML
        html += """
        <div style="margin-top: 50px; padding-top: 20px; border-top: 1px solid #ddd; text-align: center; color: #999;">
            <p>报告生成时间: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
        </div>
    </div>
</body>
</html>
"""
        
        return html
    
    def generate_markdown_report(self, output_path: str = None):
        """
        生成Markdown格式的评估报告
        
        Args:
            output_path: 输出路径
        """
        if output_path is None:
            output_path = self.results_dir / "report.md"
        
        summary, detailed_results = self.load_results()
        
        md = f"""# 模型评估报告

## 基本信息

- **模型路径**: {summary['model_path']}
- **评估时间**: {summary['timestamp']}
- **GPU数量**: {summary['config']['gpu_count']}
- **批次大小**: {summary['config']['batch_size']}
- **温度**: {summary['config']['temperature']}
- **Top-p**: {summary['config']['top_p']}

## 总体结果

"""
        
        # 添加总体结果表格
        md += "| 数据集 | 总样本数 | 正确数 | 准确率 |\n"
        md += "|--------|---------|--------|--------|\n"
        
        for dataset_name, result in summary['datasets'].items():
            accuracy_percent = result['accuracy'] * 100
            md += f"| {dataset_name.upper()} | {result['total']} | {result['correct']} | {accuracy_percent:.2f}% |\n"
        
        # 添加各数据集的详细结果
        for dataset_name, dataset_results in detailed_results.items():
            md += f"\n## {dataset_name.upper()} 详细结果\n\n"
            
            # 基本统计
            md += f"- **总样本数**: {dataset_results['total']}\n"
            md += f"- **正确数**: {dataset_results['correct']}\n"
            md += f"- **准确率**: {dataset_results['accuracy']*100:.2f}%\n\n"
            
            # 按主题统计
            if 'subject_stats' in dataset_results:
                md += "### 按主题统计\n\n"
                md += "| 主题 | 总数 | 正确数 | 准确率 |\n"
                md += "|------|------|--------|--------|\n"
                
                for subject, stats in sorted(dataset_results['subject_stats'].items()):
                    accuracy_percent = stats['accuracy'] * 100
                    md += f"| {subject} | {stats['total']} | {stats['correct']} | {accuracy_percent:.2f}% |\n"
                md += "\n"
            
            # 按难度统计
            if 'level_stats' in dataset_results:
                md += "### 按难度统计\n\n"
                md += "| 难度 | 总数 | 正确数 | 准确率 |\n"
                md += "|------|------|--------|--------|\n"
                
                for level, stats in sorted(dataset_results['level_stats'].items()):
                    accuracy_percent = stats['accuracy'] * 100
                    md += f"| Level {level} | {stats['total']} | {stats['correct']} | {accuracy_percent:.2f}% |\n"
                md += "\n"
        
        md += f"\n---\n*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(md)
        
        print(f"Markdown报告已生成: {output_path}")
        return output_path


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="生成评估报告")
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="评估结果目录"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=['html', 'markdown', 'both'],
        default='both',
        help="报告格式"
    )
    
    args = parser.parse_args()
    
    generator = ReportGenerator(args.results_dir)
    
    if args.format in ['html', 'both']:
        generator.generate_html_report()
    
    if args.format in ['markdown', 'both']:
        generator.generate_markdown_report()
    
    print("\n报告生成完成!")


if __name__ == "__main__":
    main()


