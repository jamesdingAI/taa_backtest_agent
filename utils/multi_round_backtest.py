"""
多轮回测管理器
支持参数网格搜索和策略优化
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import sys
import random

from config.strategy_config import StrategyConfig, get_strategy_config, create_custom_config
from agents.trading_agent import TradingBacktestAgent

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

def print_realtime(message):
    """实时输出函数，确保立即显示在终端"""
    print(message)
    sys.stdout.flush()  # 强制刷新输出缓冲区

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiRoundBacktestManager:
    """多轮回测管理器"""
    
    def __init__(self, agent: TradingBacktestAgent):
        self.agent = agent
        self.results = []
        
    def generate_parameter_grid(self, base_config: str = 'balanced', 
                              custom_params: Dict = None, max_rounds: int = 50) -> List[Dict]:
        """生成参数网格"""
        base_strategy_config = get_strategy_config(base_config)
        
        # 默认参数网格
        default_grid = {
            'risk_percent': [0.01, 0.02, 0.03],
            'commission': [0.0003, 0.0005, 0.001],
            'buy_threshold': [0.3, 0.5, 0.7],
            'sell_threshold': [0.3, 0.5, 0.7],
            'combination_mode': ['any', 'majority', 'weighted_vote']
        }
        
        # 策略特定参数网格
        # 注意：参数键需与TradingStrategy中各策略方法读取的键一致
        # TradingStrategy中期望的键：
        # - trend_breakout: volume_threshold, price_threshold, rsi_threshold
        # - volume_pullback: ma_deviation, volume_shrink_ratio, support_buffer
        # - oversold_rebound: rsi_threshold, stoch_threshold, volume_confirm
        # - ma_bullish: require_price_above_ma, require_macd_bullish, ma_buffer
        strategy_grid = {
            'trend_breakout': {
                'volume_threshold': [1.2, 1.5, 2.0],
                'price_threshold': [0.01, 0.02, 0.03],
                'rsi_threshold': [60, 65, 70]
            },
            'volume_pullback': {
                'ma_deviation': [0.01, 0.02, 0.03],
                'volume_shrink_ratio': [0.6, 0.7, 0.8],
                'support_buffer': [1.00, 1.01, 1.02]
            },
            'oversold_rebound': {
                'rsi_threshold': [25, 30, 35],
                'stoch_threshold': [15, 20, 25],
                'volume_confirm': [True, False]
            },
            'ma_bullish': {
                'ma_buffer': [0.0, 0.005, 0.01],
                'require_price_above_ma': [True, False],
                'require_macd_bullish': [True, False]
            }
        }
        
        # 合并自定义参数
        if custom_params:
            for key, value in custom_params.items():
                if key in default_grid:
                    default_grid[key] = value
                elif key in strategy_grid:
                    strategy_grid[key].update(value)
        
        # 生成参数组合
        param_combinations = []
        
        # 基础参数组合
        base_keys = list(default_grid.keys())
        base_values = list(default_grid.values())
        
        # 为每个策略预先生成全部组合列表，用于跨轮次分散
        strategy_combos_per_strategy: Dict[str, List[Dict]] = {}
        for strategy_name, params in strategy_grid.items():
            if len(params) > 0:
                keys = list(params.keys())
                values = list(params.values())
                combos = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
                # 若组合过多，可在此处采样；当前保留全部以增加分散度
                strategy_combos_per_strategy[strategy_name] = combos
            else:
                strategy_combos_per_strategy[strategy_name] = [{}]
        
        for idx, base_combo in enumerate(itertools.product(*base_values)):
            base_params = dict(zip(base_keys, base_combo))

            # 根据轮次索引在各策略的组合列表中取不同项，实现跨轮分散
            strategy_params = {}
            for strategy_name, combos in strategy_combos_per_strategy.items():
                selected = combos[idx % len(combos)] if combos else {}
                strategy_params[strategy_name] = selected

            # 创建完整的参数配置
            full_config = {
                'base_params': base_params,
                'strategy_params': strategy_params
            }
            param_combinations.append(full_config)

        # 为了提升不同轮次的差异性，在截断前进行随机打散（使用固定种子保证可复现）
        rng = random.Random(42)
        rng.shuffle(param_combinations)
        # 保持与现有接口一致：按max_rounds截断，避免组合爆炸
        return param_combinations[:max_rounds]
    
    def create_strategy_config_from_params(self, params: Dict) -> StrategyConfig:
        """从参数创建策略配置"""
        base_params = params.get('base_params', {})
        strategy_params = params.get('strategy_params', {})
        
        # 构造买入策略配置（仅覆盖买入策略，卖出策略使用默认配置）
        buy_strategies_cfg = {}
        for strategy in ['trend_breakout', 'volume_pullback', 'oversold_rebound', 'ma_bullish']:
            buy_strategies_cfg[strategy] = {
                'enabled': True,
                'weight': 1.0,
                'params': strategy_params.get(strategy, {})
            }

        # 直接实例化StrategyConfig，并注入参数，使TradingStrategy能读取到这些变化
        custom_config = StrategyConfig(
            risk_percent=base_params.get('risk_percent', 0.02),
            buy_threshold=base_params.get('buy_threshold', 0.5),
            sell_threshold=base_params.get('sell_threshold', 0.5),
            combination_mode=base_params.get('combination_mode', 'majority'),
            buy_strategies=buy_strategies_cfg
        )
        return custom_config
    
    def run_single_round(self, assets: List[str], start_date: str, end_date: str,
                        initial_capital: float, params: Dict, round_id: int,
                        risk_free_annual_rate: float = 0.0) -> Dict:
        """运行单轮回测"""
        try:
            print_realtime(f"🔄 开始第 {round_id} 轮回测...")
            logger.info(f"开始第 {round_id} 轮回测")
            
            # 创建策略配置对象（不再返回字符串ID）
            strategy_config = self.create_strategy_config_from_params(params)
            
            # 获取基础参数
            base_params = params.get('base_params', {})
            commission = base_params.get('commission', 0.0005)
            risk_percent = base_params.get('risk_percent', 0.02)
            
            # 运行回测
            backtest_result = self.agent.run_backtest(
                assets=assets,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                commission=commission,
                risk_percent=risk_percent,
                strategy_config=strategy_config,
                risk_free_annual_rate=risk_free_annual_rate
            )
            
            # 从backtest_result中提取summary信息
            summary = backtest_result.get('summary', {})
            
            # 检查是否有有效的回测结果
            if not summary or 'return_rate' not in summary:
                logger.warning(f"第 {round_id} 轮回测没有有效结果")
                return {
                    'round_id': round_id,
                    'error': '没有有效的回测结果',
                    'parameters': params,
                    'backtest_result': backtest_result
                }
            
            # 构建结果字典，使用summary中的数据
            result = {
                'round_id': round_id,
                'parameters': params,
                'strategy_config': {
                    'buy_threshold': getattr(strategy_config, 'buy_threshold', None),
                    'sell_threshold': getattr(strategy_config, 'sell_threshold', None),
                    'combination_mode': getattr(strategy_config, 'combination_mode', None),
                    'risk_percent': getattr(strategy_config, 'risk_percent', None)
                },
                'strategy_details': params.get('strategy_params', {}),
                'assets': assets,
                'initial_capital': summary.get('initial_capital', initial_capital),
                'final_capital': summary.get('final_capital', initial_capital),
                'total_return': summary.get('total_return', 0),
                'return_rate': summary.get('return_rate', 0),
                'total_assets': summary.get('total_assets', len(assets)),
                'total_trades': summary.get('total_trades', 0),
                'avg_sharpe': summary.get('avg_sharpe', 0),
                'sharpe_ratio': summary.get('avg_sharpe', 0),  # 为了兼容性
                # 使用汇总中的平均最大回撤；若缺失则从详细结果计算
                'max_drawdown': summary.get('avg_drawdown', np.mean([
                    r.get('max_drawdown', 0) for r in backtest_result.get('results', []) if 'error' not in r
                ]) if backtest_result.get('results') else 0),
                'charts': backtest_result.get('charts', []),
                'excel_reports': backtest_result.get('excel_reports', []),
                'ai_report': backtest_result.get('ai_report', ''),
                'detailed_results': backtest_result.get('results', [])
            }
            
            logger.info(f"第 {round_id} 轮回测完成，收益率: {result.get('return_rate', 0):.2f}%")
            
            return result
            
        except Exception as e:
            logger.error(f"第 {round_id} 轮回测失败: {str(e)}")
            return {
                'round_id': round_id,
                'error': str(e),
                'parameters': params
            }
    
    def run_multi_round_backtest(self, assets: List[str], start_date: str, end_date: str,
                                initial_capital: float, base_config: str = 'balanced',
                                custom_params: Dict = None, max_workers: int = 3, max_rounds: int = 50,
                                progress_callback: Optional[Any] = None,
                                risk_free_annual_rate: float = 0.0) -> List[Dict]:
        """运行多轮回测"""
        print_realtime("=" * 80)
        print_realtime("🚀 开始多轮回测")
        print_realtime("=" * 80)
        
        # 生成参数网格
        param_grid = self.generate_parameter_grid(base_config, custom_params, max_rounds)
        
        print_realtime(f"📊 生成 {len(param_grid)} 个参数组合")
        print_realtime(f"📈 资产列表: {', '.join(assets)}")
        print_realtime(f"📅 回测期间: {start_date} 至 {end_date}")
        print_realtime(f"💰 初始资金: {initial_capital:,.0f}")
        print_realtime(f"🔧 并行线程数: {max_workers}")
        print_realtime("-" * 80)
        logger.info(f"生成 {len(param_grid)} 个参数组合")
        
        results = []
        completed_count = 0
        success_count = 0
        failed_count = 0
        
        # 使用线程池并行执行
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_round = {
                executor.submit(
                    self.run_single_round, 
                    assets, start_date, end_date, initial_capital, params, i+1,
                    risk_free_annual_rate
                ): i+1 
                for i, params in enumerate(param_grid)
            }
            
            # 收集结果
            for future in as_completed(future_to_round):
                round_id = future_to_round[future]
                completed_count += 1
                
                try:
                    result = future.result()
                    results.append(result)
                    
                    # 检查是否成功
                    if 'error' in result:
                        failed_count += 1
                        status = "❌ 失败"
                        print_realtime(f"[{completed_count:3d}/{len(param_grid)}] 第 {round_id:3d} 轮 {status} - {result.get('error', '未知错误')}")
                        # 进度回调
                        if progress_callback:
                            try:
                                progress_callback({
                                    'round_id': round_id,
                                    'completed': completed_count,
                                    'total': len(param_grid),
                                    'success': success_count,
                                    'failed': failed_count,
                                    'status': status,
                                    'summary': {
                                        'return_rate': None,
                                        'sharpe_ratio': None,
                                        'total_trades': None,
                                    }
                                })
                            except Exception:
                                pass
                    else:
                        success_count += 1
                        status = "✅ 成功"
                        return_rate = result.get('return_rate', 0)
                        sharpe_ratio = result.get('sharpe_ratio', 0)
                        max_drawdown = result.get('max_drawdown', 0)
                        # 注意：return_rate 与 max_drawdown 已为百分比数值，此处仅加百分号不再二次乘百
                        print_realtime(f"[{completed_count:3d}/{len(param_grid)}] 第 {round_id:3d} 轮 {status} - 收益率: {return_rate:6.2f}%, 夏普: {sharpe_ratio:5.2f}, 最大回撤: {max_drawdown:6.2f}%")
                        # 进度回调
                        if progress_callback:
                            try:
                                progress_callback({
                                    'round_id': round_id,
                                    'completed': completed_count,
                                    'total': len(param_grid),
                                    'success': success_count,
                                    'failed': failed_count,
                                    'status': status,
                                    'summary': {
                                        'return_rate': return_rate,
                                        'sharpe_ratio': sharpe_ratio,
                                        'total_trades': result.get('total_trades', 0),
                                    }
                                })
                            except Exception:
                                pass
                        
                except Exception as e:
                    failed_count += 1
                    logger.error(f"第 {round_id} 轮回测异常: {str(e)}")
                    print_realtime(f"[{completed_count:3d}/{len(param_grid)}] 第 {round_id:3d} 轮 ❌ 异常 - {str(e)}")
                    results.append({
                        'round_id': round_id,
                        'error': str(e)
                    })
                
                # 显示进度统计（每轮都显示，提升实时性）
                progress = completed_count / len(param_grid) * 100
                print_realtime(f"📊 进度统计: {progress:5.1f}% ({completed_count}/{len(param_grid)}) | 成功: {success_count} | 失败: {failed_count}")
                print_realtime("-" * 80)
        
        # 按round_id排序
        results.sort(key=lambda x: x.get('round_id', 0))
        
        self.results = results
        print_realtime("🎉 多轮回测完成！")
        print_realtime(f"📊 总计: {len(results)} 轮 | 成功: {success_count} 轮 | 失败: {failed_count} 轮")
        print_realtime("=" * 80)
        logger.info(f"多轮回测完成，共 {len(results)} 轮")
        # 完成回调
        if progress_callback:
            try:
                progress_callback({
                    'round_id': None,
                    'completed': completed_count,
                    'total': len(param_grid),
                    'success': success_count,
                    'failed': failed_count,
                    'status': '🎉 完成',
                    'summary': {}
                })
            except Exception:
                pass
        
        return results
    
    def analyze_results(self) -> Dict:
        """分析多轮回测结果"""
        print_realtime("📊 开始分析多轮回测结果...")
        
        if not self.results:
            print_realtime("❌ 没有回测结果可供分析")
            return {}
        
        # 过滤有效结果 - 检查是否包含error字段，如果没有error且有return_rate则为有效结果
        valid_results = [r for r in self.results if 'error' not in r and 'return_rate' in r and r['return_rate'] is not None]
        print_realtime(f"📈 有效结果: {len(valid_results)}/{len(self.results)} 轮")
        
        if not valid_results:
            print_realtime("❌ 没有有效的回测结果")
            # 检查是否所有结果都是错误
            error_results = [r for r in self.results if 'error' in r]
            if error_results:
                error_messages = [r['error'] for r in error_results]
                return {'error': f'所有回测都失败了。错误信息: {";".join(error_messages[:3])}'} # 只显示前3个错误
            else:
                return {'error': '没有有效的回测结果'}
        
        # 计算统计指标
        print_realtime("📊 计算统计指标...")
        return_rates = [r['return_rate'] for r in valid_results]
        sharpe_ratios = [r.get('sharpe_ratio', 0) for r in valid_results]
        max_drawdowns = [r.get('max_drawdown', 0) for r in valid_results]
        total_trades = [r.get('total_trades', 0) for r in valid_results]
        
        # 找到最佳结果
        print_realtime("🏆 寻找最佳结果...")
        best_return_idx = np.argmax(return_rates)
        best_sharpe_idx = np.argmax(sharpe_ratios)
        best_return_result = valid_results[best_return_idx]
        best_sharpe_result = valid_results[best_sharpe_idx]
        
        print_realtime(f"🎯 最佳收益率: {best_return_result['return_rate']:.2%} (第 {best_return_result['round_id']} 轮)")
        print_realtime(f"📈 最佳夏普比率: {best_sharpe_result.get('sharpe_ratio', 0):.2f} (第 {best_sharpe_result['round_id']} 轮)")
        
        analysis = {
            'total_rounds': len(self.results),
            'valid_rounds': len(valid_results),
            'failed_rounds': len(self.results) - len(valid_results),
            'total_trades_sum': int(np.sum(total_trades)),
            'rounds_with_no_trades': int(np.sum([1 for t in total_trades if t == 0])),
            'combination_modes_used': list({r.get('parameters', {}).get('base_params', {}).get('combination_mode', 'majority') for r in valid_results}),
            
            'return_rate_stats': {
                'mean': np.mean(return_rates),
                'std': np.std(return_rates),
                'min': np.min(return_rates),
                'max': np.max(return_rates),
                'median': np.median(return_rates)
            },
            
            'sharpe_ratio_stats': {
                'mean': np.mean(sharpe_ratios),
                'std': np.std(sharpe_ratios),
                'min': np.min(sharpe_ratios),
                'max': np.max(sharpe_ratios),
                'median': np.median(sharpe_ratios)
            },
            
            'max_drawdown_stats': {
                'mean': np.mean(max_drawdowns),
                'std': np.std(max_drawdowns),
                'min': np.min(max_drawdowns),
                'max': np.max(max_drawdowns),
                'median': np.median(max_drawdowns)
            },
            
            'best_return_result': {
                'round_id': best_return_result['round_id'],
                'return_rate': best_return_result['return_rate'],
                'sharpe_ratio': best_return_result.get('sharpe_ratio', 0),
                'max_drawdown': best_return_result.get('max_drawdown', 0),
                'parameters': best_return_result.get('parameters', {})
            },
            
            'best_sharpe_result': {
                'round_id': best_sharpe_result['round_id'],
                'return_rate': best_sharpe_result['return_rate'],
                'sharpe_ratio': best_sharpe_result.get('sharpe_ratio', 0),
                'max_drawdown': best_sharpe_result.get('max_drawdown', 0),
                'parameters': best_sharpe_result.get('parameters', {})
            }
        }
        
        return analysis
    
    def save_results(self, output_path: str):
        """保存回测结果与报告，包含策略细节"""
        print_realtime("💾 开始保存回测结果...")
        
        if not self.results:
            print_realtime("❌ 没有结果可保存")
            return
        
        # 保存详细结果（多Sheet：结果、策略详情、汇总）
        print_realtime("📊 保存详细结果到Excel（含策略详情）...")
        results_df = pd.DataFrame(self.results)
        excel_path = f"{output_path}_detailed.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 原始结果
            results_df.to_excel(writer, sheet_name='结果', index=False)

            # 策略详情（扁平化）
            def _flatten_strategy_row(r: Dict) -> Dict:
                base = r.get('parameters', {}).get('base_params', {})
                strat = r.get('parameters', {}).get('strategy_params', {})
                row = {
                    'round_id': r.get('round_id'),
                    'return_rate': r.get('return_rate', 0),
                    'total_trades': r.get('total_trades', 0),
                }
                row.update(base)
                for sname, sparams in strat.items():
                    for k, v in sparams.items():
                        row[f'{sname}.{k}'] = v
                return row

            flattened_rows = [_flatten_strategy_row(r) for r in self.results if 'error' not in r]
            if flattened_rows:
                strategy_df = pd.DataFrame(flattened_rows)
                strategy_df.to_excel(writer, sheet_name='策略详情', index=False)

            # 汇总信息
            analysis = self.analyze_results()
            summary_rows = [
                {'指标': '总轮次', '值': analysis.get('total_rounds', 0)},
                {'指标': '有效轮次', '值': analysis.get('valid_rounds', 0)},
                {'指标': '总交易次数', '值': analysis.get('total_trades_sum', 0)},
                {'指标': '零交易轮次', '值': analysis.get('rounds_with_no_trades', 0)},
                {'指标': '平均收益率(%)', '值': round(analysis.get('return_rate_stats', {}).get('mean', 0) * 100, 2)},
                {'指标': '最高收益率(%)', '值': round(analysis.get('return_rate_stats', {}).get('max', 0) * 100, 2)},
                {'指标': '最低收益率(%)', '值': round(analysis.get('return_rate_stats', {}).get('min', 0) * 100, 2)},
                {'指标': '平均夏普比率', '值': round(analysis.get('sharpe_ratio_stats', {}).get('mean', 0), 3)},
                {'指标': '平均最大回撤(%)', '值': round(analysis.get('max_drawdown_stats', {}).get('mean', 0) * 100, 2)},
                {'指标': '组合模式使用', '值': ','.join(analysis.get('combination_modes_used', []))},
            ]
            summary_df = pd.DataFrame(summary_rows)
            summary_df.to_excel(writer, sheet_name='汇总', index=False)
        print_realtime(f"✅ Excel文件已保存: {excel_path}")
        
        # 保存分析结果
        print_realtime("📈 保存分析结果到JSON（含策略参数）...")
        analysis = self.analyze_results()
        json_path = f"{output_path}_analysis.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            analysis_converted = convert_numpy_types(analysis)
            json.dump(analysis_converted, f, ensure_ascii=False, indent=2)
        print_realtime(f"✅ JSON文件已保存: {json_path}")

        # 保存完整结果（含每轮策略详情）
        full_json_path = f"{output_path}_full.json"
        # 过滤不可序列化的内容（如DataFrame），保留关键指标与参数
        safe_results = []
        for r in self.results:
            r_copy = dict(r)
            # 移除详细DataFrame等重内容，避免JSON序列化失败
            if 'detailed_results' in r_copy:
                r_copy.pop('detailed_results')
            # charts中若包含非路径对象也跳过
            charts = r_copy.get('charts', [])
            r_copy['charts'] = [c for c in charts if isinstance(c, (str, bytes))]
            safe_results.append(convert_numpy_types(r_copy))

        with open(full_json_path, 'w', encoding='utf-8') as f:
            full_payload = {
                'results': safe_results,
                'analysis': convert_numpy_types(analysis)
            }
            json.dump(full_payload, f, ensure_ascii=False, indent=2)
        print_realtime(f"✅ 完整JSON文件已保存: {full_json_path}")

        # 生成综合HTML报告（包含策略对比与图表）
        try:
            from utils.report_generator import ComprehensiveReportGenerator
            output_dir = os.path.join(os.path.dirname(output_path) or '.', 'comprehensive_report')
            os.makedirs(output_dir, exist_ok=True)
            gen = ComprehensiveReportGenerator(output_dir=output_dir)
            report_paths = gen.generate_comprehensive_report(self.results, analysis)
            print_realtime(f"📝 HTML报告: {report_paths.get('html_report', '')}")
            print_realtime(f"📘 汇总Excel: {report_paths.get('summary_excel', '')}")
        except Exception as e:
            print_realtime(f"⚠️ 生成综合报告失败: {e}")
        
        print_realtime("🎉 所有结果保存完成！")
        logger.info(f"结果已保存到 {output_path}")