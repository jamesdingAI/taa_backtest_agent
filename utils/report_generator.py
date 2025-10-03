"""
综合回测报告生成器
包含多轮回测结果对比分析
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Any, Optional
import json
from jinja2 import Template
import base64
from io import BytesIO

def convert_numpy_types(obj):
    """将numpy数据类型转换为Python原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class ComprehensiveReportGenerator:
    """综合回测报告生成器"""
    
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def _image_to_base64(self, image_path: str) -> str:
        """将图片文件转换为base64编码"""
        try:
            with open(image_path, 'rb') as img_file:
                img_data = img_file.read()
                base64_string = base64.b64encode(img_data).decode('utf-8')
                return f"data:image/png;base64,{base64_string}"
        except Exception as e:
            print(f"转换图片 {image_path} 为base64失败: {e}")
            return ""
    
    def generate_performance_charts(self, results: List[Dict], analysis: Dict) -> Dict[str, str]:
        """生成性能图表"""
        chart_paths = {}
        
        # 过滤有效结果
        valid_results = [r for r in results if 'error' not in r and 'return_rate' in r]
        
        if not valid_results:
            return chart_paths
        
        # 1. 收益率分布图
        fig, ax = plt.subplots(figsize=(10, 6))
        return_rates = [r['return_rate'] for r in valid_results]
        ax.hist(return_rates, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(np.mean(return_rates), color='red', linestyle='--', label=f'平均值: {np.mean(return_rates):.2f}%')
        ax.axvline(np.median(return_rates), color='green', linestyle='--', label=f'中位数: {np.median(return_rates):.2f}%')
        ax.set_xlabel('收益率 (%)')
        ax.set_ylabel('频次')
        ax.set_title('收益率分布')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        chart_path = os.path.join(self.output_dir, 'return_distribution.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths['return_distribution'] = chart_path
        
        # 2. 收益率 vs 夏普比率散点图
        fig, ax = plt.subplots(figsize=(10, 6))
        sharpe_ratios = [r.get('sharpe_ratio', 0) for r in valid_results]
        scatter = ax.scatter(return_rates, sharpe_ratios, alpha=0.6, c=return_rates, cmap='viridis')
        ax.set_xlabel('收益率 (%)')
        ax.set_ylabel('夏普比率')
        ax.set_title('收益率 vs 夏普比率')
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, label='收益率 (%)')
        
        chart_path = os.path.join(self.output_dir, 'return_vs_sharpe.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths['return_vs_sharpe'] = chart_path
        
        # 3. 最大回撤分布图
        fig, ax = plt.subplots(figsize=(10, 6))
        max_drawdowns = [abs(r.get('max_drawdown', 0)) for r in valid_results]
        ax.hist(max_drawdowns, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        ax.axvline(np.mean(max_drawdowns), color='red', linestyle='--', label=f'平均值: {np.mean(max_drawdowns):.2f}%')
        ax.set_xlabel('最大回撤 (%)')
        ax.set_ylabel('频次')
        ax.set_title('最大回撤分布')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        chart_path = os.path.join(self.output_dir, 'drawdown_distribution.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths['drawdown_distribution'] = chart_path
        
        # 4. 策略参数影响分析
        self._generate_parameter_analysis_charts(valid_results, chart_paths)
        
        return chart_paths
    
    def _generate_parameter_analysis_charts(self, results: List[Dict], chart_paths: Dict):
        """生成策略参数影响分析图表"""
        # 提取参数数据
        param_data = []
        for result in results:
            params = result.get('parameters', {}).get('base_params', {})
            param_data.append({
                'return_rate': result['return_rate'],
                'sharpe_ratio': result.get('sharpe_ratio', 0),
                'risk_percent': params.get('risk_percent', 0.02),
                'commission': params.get('commission', 0.0005),
                'buy_threshold': params.get('buy_threshold', 0.5),
                'sell_threshold': params.get('sell_threshold', 0.5),
                'combination_mode': params.get('combination_mode', 'majority')
            })
        
        if not param_data:
            return
        
        param_df = pd.DataFrame(param_data)
        
        # 风险比例影响分析
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 风险比例 vs 收益率
        risk_groups = param_df.groupby('risk_percent')['return_rate'].mean()
        axes[0, 0].bar(risk_groups.index, risk_groups.values, alpha=0.7, color='skyblue')
        axes[0, 0].set_xlabel('风险比例')
        axes[0, 0].set_ylabel('平均收益率 (%)')
        axes[0, 0].set_title('风险比例对收益率的影响')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 手续费 vs 收益率
        commission_groups = param_df.groupby('commission')['return_rate'].mean()
        axes[0, 1].bar(commission_groups.index, commission_groups.values, alpha=0.7, color='lightgreen')
        axes[0, 1].set_xlabel('手续费')
        axes[0, 1].set_ylabel('平均收益率 (%)')
        axes[0, 1].set_title('手续费对收益率的影响')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 买入阈值 vs 收益率
        buy_threshold_groups = param_df.groupby('buy_threshold')['return_rate'].mean()
        axes[1, 0].bar(buy_threshold_groups.index, buy_threshold_groups.values, alpha=0.7, color='lightcoral')
        axes[1, 0].set_xlabel('买入阈值')
        axes[1, 0].set_ylabel('平均收益率 (%)')
        axes[1, 0].set_title('买入阈值对收益率的影响')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 组合模式 vs 收益率
        mode_groups = param_df.groupby('combination_mode')['return_rate'].mean()
        axes[1, 1].bar(range(len(mode_groups)), mode_groups.values, alpha=0.7, color='gold')
        axes[1, 1].set_xticks(range(len(mode_groups)))
        axes[1, 1].set_xticklabels(mode_groups.index, rotation=45)
        axes[1, 1].set_ylabel('平均收益率 (%)')
        axes[1, 1].set_title('组合模式对收益率的影响')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        chart_path = os.path.join(self.output_dir, 'parameter_analysis.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        chart_paths['parameter_analysis'] = chart_path
    
    def generate_summary_table(self, results: List[Dict], analysis: Dict) -> pd.DataFrame:
        """生成汇总表格"""
        valid_results = [r for r in results if 'error' not in r and 'return_rate' in r]
        
        if not valid_results:
            return pd.DataFrame()
        
        # 创建汇总数据
        summary_data = []
        
        # 按收益率排序，取前10名
        top_results = sorted(valid_results, key=lambda x: x['return_rate'], reverse=True)[:10]
        
        for i, result in enumerate(top_results, 1):
            params = result.get('parameters', {}).get('base_params', {})
            summary_data.append({
                '排名': i,
                '轮次': result.get('round_id', 0),
                '收益率(%)': round(result['return_rate'], 2),
                '夏普比率': round(result.get('sharpe_ratio', 0), 3),
                '最大回撤(%)': round(abs(result.get('max_drawdown', 0)), 2),
                '总交易次数': result.get('total_trades', 0),
                '风险比例': params.get('risk_percent', 0.02),
                '手续费': params.get('commission', 0.0005),
                '买入阈值': params.get('buy_threshold', 0.5),
                '卖出阈值': params.get('sell_threshold', 0.5),
                '组合模式': params.get('combination_mode', 'majority')
            })
        
        return pd.DataFrame(summary_data)

    def generate_strategy_details_table(self, results: List[Dict]) -> pd.DataFrame:
        """生成策略详情表（扁平化每轮参数）"""
        rows = []
        for r in results:
            if 'error' in r:
                continue
            base = r.get('parameters', {}).get('base_params', {})
            strat = r.get('parameters', {}).get('strategy_params', {})
            row = {
                '轮次': r.get('round_id'),
                '收益率(%)': round(float(r.get('return_rate', 0)) * 100, 2),
                '总交易次数': r.get('total_trades', 0),
            }
            # 基础参数
            row.update({
                '风险比例': base.get('risk_percent', 0.02),
                '手续费': base.get('commission', 0.0005),
                '买入阈值': base.get('buy_threshold', 0.5),
                '卖出阈值': base.get('sell_threshold', 0.5),
                '组合模式': base.get('combination_mode', 'majority'),
            })
            # 策略参数（扁平化）
            for sname, sparams in strat.items():
                for k, v in sparams.items():
                    row[f'{sname}.{k}'] = v
            rows.append(row)
        return pd.DataFrame(rows)

    def generate_html_report(self, results: List[Dict], analysis: Dict, 
                           chart_paths: Dict, summary_table: pd.DataFrame,
                           strategy_details_table: pd.DataFrame) -> str:
        """生成HTML报告"""
        
        html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>多轮回测综合报告</title>
    <style>
        body { font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        h1, h2, h3 { color: #333; }
        .summary-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }
        .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; text-align: center; }
        .stat-value { font-size: 2em; font-weight: bold; }
        .stat-label { font-size: 0.9em; opacity: 0.9; }
        .chart-container { margin: 20px 0; text-align: center; }
        .chart-container img { max-width: 100%; height: auto; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background-color: #f8f9fa; font-weight: bold; }
        tr:hover { background-color: #f5f5f5; }
        .best-result { background-color: #d4edda; border-left: 4px solid #28a745; padding: 15px; margin: 10px 0; border-radius: 5px; }
        .timestamp { color: #666; font-size: 0.9em; }
        .alert { padding: 15px; margin: 20px 0; border-radius: 5px; }
        .alert-danger { background-color: #f8d7da; border-left: 4px solid #dc3545; color: #721c24; }
        .alert-warning { background-color: #fff3cd; border-left: 4px solid #ffc107; color: #856404; }
    </style>
</head>
<body>
    <div class="container">
        <h1>多轮回测综合报告</h1>
        <p class="timestamp">生成时间: {{ timestamp }}</p>
        
        <h2>总体统计</h2>
        {% if 'error' in analysis %}
        <div class="alert alert-danger">
            <h3>错误信息</h3>
            <p>{{ analysis['error'] }}</p>
        </div>
        {% elif 'return_rate_stats' in analysis %}
        <div class="summary-stats">
            <div class="stat-card">
                <div class="stat-value">{{ analysis.get('total_rounds', 0) }}</div>
                <div class="stat-label">总轮次</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ analysis.get('valid_rounds', 0) }}</div>
                <div class="stat-label">有效轮次</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ "%.2f"|format(analysis['return_rate_stats']['mean']) }}%</div>
                <div class="stat-label">平均收益率</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ "%.3f"|format(analysis['sharpe_ratio_stats']['mean']) }}</div>
                <div class="stat-label">平均夏普比率</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ "%.2f"|format(analysis['return_rate_stats']['max']) }}%</div>
                <div class="stat-label">最高收益率</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ "%.2f"|format(analysis['max_drawdown_stats']['mean']) }}%</div>
                <div class="stat-label">平均最大回撤</div>
            </div>
        </div>
        {% else %}
        <div class="alert alert-warning">
            <h3>警告</h3>
            <p>没有可用的统计数据</p>
        </div>
        {% endif %}
        
        {% if 'best_return_result' in analysis and 'best_sharpe_result' in analysis %}
        <h2>最佳策略配置</h2>
        <div class="best-result">
            <h3>最高收益率配置 (第{{ analysis['best_return_result']['round_id'] }}轮)</h3>
            <p><strong>收益率:</strong> {{ "%.2f"|format(analysis['best_return_result']['return_rate']) }}%</p>
            <p><strong>夏普比率:</strong> {{ "%.3f"|format(analysis['best_return_result']['sharpe_ratio']) }}</p>
            <p><strong>最大回撤:</strong> {{ "%.2f"|format(analysis['best_return_result']['max_drawdown']) }}%</p>
        </div>
        
        <div class="best-result">
            <h3>最高夏普比率配置 (第{{ analysis['best_sharpe_result']['round_id'] }}轮)</h3>
            <p><strong>收益率:</strong> {{ "%.2f"|format(analysis['best_sharpe_result']['return_rate']) }}%</p>
            <p><strong>夏普比率:</strong> {{ "%.3f"|format(analysis['best_sharpe_result']['sharpe_ratio']) }}</p>
            <p><strong>最大回撤:</strong> {{ "%.2f"|format(analysis['best_sharpe_result']['max_drawdown']) }}%</p>
        </div>
        {% endif %}
        
        <h2>性能分析图表</h2>
        {% for chart_name, chart_path in chart_paths.items() %}
        <div class="chart-container">
            <h3>{{ chart_titles.get(chart_name, chart_name) }}</h3>
            <img src="{{ chart_path }}" alt="{{ chart_name }}">
        </div>
        {% endfor %}
        
        <h2>Top 10 策略配置</h2>
        {{ summary_table_html|safe }}

        <h2>策略详情（每轮参数与交易）</h2>
        {{ strategy_details_table_html|safe }}
        
        {% if 'return_rate_stats' in analysis %}
        <h2>详细统计信息</h2>
        <h3>收益率统计</h3>
        <ul>
            <li>平均值: {{ "%.2f"|format(analysis['return_rate_stats']['mean']) }}%</li>
            <li>标准差: {{ "%.2f"|format(analysis['return_rate_stats']['std']) }}%</li>
            <li>最小值: {{ "%.2f"|format(analysis['return_rate_stats']['min']) }}%</li>
            <li>最大值: {{ "%.2f"|format(analysis['return_rate_stats']['max']) }}%</li>
            <li>中位数: {{ "%.2f"|format(analysis['return_rate_stats']['median']) }}%</li>
        </ul>
        
        <h3>夏普比率统计</h3>
        <ul>
            <li>平均值: {{ "%.3f"|format(analysis['sharpe_ratio_stats']['mean']) }}</li>
            <li>标准差: {{ "%.3f"|format(analysis['sharpe_ratio_stats']['std']) }}</li>
            <li>最小值: {{ "%.3f"|format(analysis['sharpe_ratio_stats']['min']) }}</li>
            <li>最大值: {{ "%.3f"|format(analysis['sharpe_ratio_stats']['max']) }}</li>
            <li>中位数: {{ "%.3f"|format(analysis['sharpe_ratio_stats']['median']) }}</li>
        </ul>
        
        <h3>最大回撤统计</h3>
        <ul>
            <li>平均值: {{ "%.2f"|format(analysis['max_drawdown_stats']['mean']) }}%</li>
            <li>标准差: {{ "%.2f"|format(analysis['max_drawdown_stats']['std']) }}%</li>
            <li>最小值: {{ "%.2f"|format(analysis['max_drawdown_stats']['min']) }}%</li>
            <li>最大值: {{ "%.2f"|format(analysis['max_drawdown_stats']['max']) }}%</li>
            <li>中位数: {{ "%.2f"|format(analysis['max_drawdown_stats']['median']) }}%</li>
        </ul>
        {% endif %}
    </div>
</body>
</html>
        """
        
        # 图表标题映射
        chart_titles = {
            'return_distribution': '收益率分布',
            'return_vs_sharpe': '收益率 vs 夏普比率',
            'drawdown_distribution': '最大回撤分布',
            'parameter_analysis': '参数影响分析'
        }
        
        # 转换表格为HTML
        summary_table_html = summary_table.to_html(classes='table', table_id='summary-table', escape=False)
        strategy_details_table_html = strategy_details_table.to_html(classes='table', table_id='strategy-details-table', escape=False)
        
        # 将图片路径转换为base64编码
        chart_base64 = {}
        for chart_name, chart_path in chart_paths.items():
            if os.path.exists(chart_path):
                chart_base64[chart_name] = self._image_to_base64(chart_path)
            else:
                chart_base64[chart_name] = ""
        
        # 渲染模板
        template = Template(html_template)
        html_content = template.render(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            analysis=analysis,
            chart_paths=chart_base64,  # 使用base64编码的图片
            chart_titles=chart_titles,
            summary_table_html=summary_table_html
            ,strategy_details_table_html=strategy_details_table_html
        )
        
        # 保存HTML文件
        html_path = os.path.join(self.output_dir, 'comprehensive_report.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return html_path
    
    def generate_comprehensive_report(self, results: List[Dict], analysis: Dict) -> Dict[str, str]:
        """生成综合报告"""
        report_paths = {}
        
        # 生成图表
        chart_paths = self.generate_performance_charts(results, analysis)
        
        # 生成汇总表格
        summary_table = self.generate_summary_table(results, analysis)
        strategy_details_table = self.generate_strategy_details_table(results)
        
        # 保存汇总表格
        excel_path = os.path.join(self.output_dir, 'summary_table.xlsx')
        summary_table.to_excel(excel_path, index=False)
        report_paths['summary_excel'] = excel_path
        
        # 生成HTML报告（含策略详情）
        html_path = self.generate_html_report(results, analysis, chart_paths, summary_table, strategy_details_table)
        report_paths['html_report'] = html_path
        
        # 保存分析结果JSON
        json_path = os.path.join(self.output_dir, 'analysis_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            # 转换numpy数据类型为Python原生类型
            analysis_converted = convert_numpy_types(analysis)
            json.dump(analysis_converted, f, ensure_ascii=False, indent=2)
        report_paths['analysis_json'] = json_path
        
        # 添加图表路径
        report_paths.update(chart_paths)
        
        return report_paths