"""
交易回测智能体
基于LangChain实现的智能交易策略回测系统
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import backtrader as bt
import tushare as ts
# 可选导入AKShare，作为默认数据源
try:
    import akshare as ak
except Exception:
    ak = None
from langchain.llms.base import LLM
from langchain.schema import BaseMessage, HumanMessage
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.prompts import PromptTemplate
import requests
import json

from config import config, get_llm_config
from config.strategy_config import StrategyConfig, get_strategy_config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def _parse_symbol(symbol: str) -> (str, str):
    """
    解析股票代码，分离出代码和市场标识。
    - 港股代码格式: 5位数字 + .HK
    - A股/ETF代码格式: 6位数字 + .SH/.SZ
    """
    if '.' in symbol:
        parts = symbol.split('.')
        code = parts[0]
        market = parts[1].upper()
        return code, market
    # 默认返回 (symbol, None)
    return symbol, None


# +++ Helper functions moved to top level +++
def _parse_symbol(symbol: str) -> tuple[str, str]:
    """解析股票代码，分离出代码和市场标识"""
    if '.' in symbol:
        parts = symbol.split('.')
        code = parts[0]
        market = parts[1].upper()
        return code, market
    # 默认返回 (symbol, None)
    return symbol, None

def _standardize_df(df: pd.DataFrame, date_col: str,
                     open_col: str, high_col: str, low_col: str,
                     close_col: str, vol_col: str) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    df = df.rename(columns={
        date_col: 'datetime',
        open_col: 'open',
        high_col: 'high',
        low_col: 'low',
        close_col: 'close',
        vol_col: 'volume'
    })
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=required_cols)
    df = df.set_index('datetime')
    return df[required_cols]

def _validate_and_standardize(df, source, interface, col_map, symbol):
    if df is None or df.empty:
        print(f"[{symbol}] {source}.{interface}: Call returned empty data.")
        return None
    
    print(f"[{symbol}] {source}.{interface}: Successfully retrieved {len(df)} records. Columns: {list(df.columns)}")
    
    required_cols = set(col_map.values())
    if not required_cols.issubset(df.columns):
        print(f"[{symbol}] {source}.{interface}: Data is missing required columns. Needed: {required_cols}, Got: {set(df.columns)}")
        return None
    
    print(f"[{symbol}] {source}.{interface}: Column validation passed.")
    return _standardize_df(df, **col_map)
# +++ End of helper functions +++


class DeepSeekLLM(LLM):
    """DeepSeek大模型包装器"""
    
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    
    def __init__(self, api_key: str, **kwargs):
        if not api_key or api_key.strip() == "":
            raise ValueError("DeepSeek API密钥不能为空，请在侧边栏配置API密钥")
        
        # 将api_key传递给父类初始化
        super().__init__(api_key=api_key, **kwargs)
    
    @property
    def _llm_type(self) -> str:
        return "deepseek"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """调用DeepSeek API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 2000
        }
        
        # 重试机制
        max_retries = 3
        timeout = 120  # 增加到120秒
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=timeout
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
            except requests.exceptions.Timeout as e:
                if attempt == max_retries - 1:
                    return f"API调用失败: 连续{max_retries}次超时，请检查网络连接或稍后重试"
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    return f"API调用失败: {str(e)}"
            except Exception as e:
                if attempt == max_retries - 1:
                    return f"API调用失败: {str(e)}"
        
        return "API调用失败: 未知错误"

class TradingStrategy(bt.Strategy):
    """改进的可配置交易策略"""
    
    params = (
        ('risk_percent', 0.02),
        ('lookback_period', 20),
        ('strategy_config', None),
    )

    def __init__(self):
        # 获取策略配置
        if isinstance(self.params.strategy_config, str):
            # 如果是字符串，调用get_strategy_config获取配置对象
            self.config = get_strategy_config(self.params.strategy_config)
        elif self.params.strategy_config is not None:
            # 如果是配置对象，直接使用
            self.config = self.params.strategy_config
        else:
            # 如果为None，使用默认配置
            self.config = get_strategy_config('balanced')
        
        # 基础技术指标
        self.ma5 = bt.indicators.SMA(self.data.close, period=5)
        self.ma10 = bt.indicators.SMA(self.data.close, period=10)
        self.ma20 = bt.indicators.SMA(self.data.close, period=20)
        
        # RSI指标
        self.rsi = bt.indicators.RSI(self.data.close, period=14)
        
        # Stochastic指标
        self.stoch = bt.indicators.Stochastic(self.data, period=14)
        
        # MACD指标
        self.macd = bt.indicators.MACD(self.data.close)
        
        # 布林带
        self.bollinger = bt.indicators.BollingerBands(self.data.close, period=20, devfactor=2)
        
        # 成交量均线
        self.vol_ma5 = bt.indicators.SMA(self.data.volume, period=5)
        
        # 状态变量
        self.last_high = 0
        self.last_low = float('inf')
        self.resistance_level = 0
        self.support_level = 0
        self.rebound_days = 0
        self.buy_reason = ""
        self.sell_reason = ""
        
        # 初始化标志，用于设置初始支撑阻力位
        self.initialized = False
        
        # 策略信号记录
        self.buy_signals = {}
        self.sell_signals = {}
        
        # 交易计数器
        self.buy_count = 0
        self.sell_count = 0

    def next(self):
        """每个交易日执行的逻辑"""
        current_date = self.data.datetime.date(0)
        current_price = self.data.close[0]
        
        # 更新支撑阻力位
        self._update_support_resistance()
        
        # 添加调试日志
        if len(self.data) % 20 == 0:  # 每20天打印一次状态
            print(f"[DEBUG] 日期: {current_date}, 价格: {current_price:.2f}, "
                  f"阻力位: {self.resistance_level:.2f}, 支撑位: {self.support_level:.2f}, "
                  f"持仓: {'是' if self.position else '否'}")
        
        # 检查买入条件
        if not self.position:
            buy_decision = self._check_buy_conditions()
            if len(self.data) % 20 == 0:  # 每20天打印一次买入检查结果
                print(f"[DEBUG] 买入检查结果: {buy_decision}")
                if hasattr(self, 'buy_signals'):
                    print(f"[DEBUG] 买入信号详情: {self.buy_signals}")
            
            if buy_decision:
                print(f"[TRADE] {current_date}: 执行买入，价格: {current_price:.2f}")
                self._execute_buy()
        
        # 检查卖出条件
        else:
            sell_reason = self._check_sell_conditions()
            if sell_reason:
                print(f"[TRADE] {current_date}: 执行卖出，原因: {sell_reason}, 价格: {current_price:.2f}")
                self._execute_sell(sell_reason)

    def _update_support_resistance(self):
        """更新支撑阻力位"""
        current_high = self.data.high[0]
        current_low = self.data.low[0]
        
        # 首次初始化支撑阻力位
        if not self.initialized:
            self.last_high = current_high
            self.last_low = current_low
            self.resistance_level = current_high
            self.support_level = current_low
            self.initialized = True
            return
        
        if current_high > self.last_high:
            self.last_high = current_high
            self.resistance_level = current_high
        
        if current_low < self.last_low:
            self.last_low = current_low
            self.support_level = current_low

    def _check_buy_conditions(self):
        """检查买入条件 - 支持策略组合"""
        # 重置信号记录
        self.buy_signals = {}
        
        # 计算各策略信号
        strategies = {
            'trend_breakout': self._trend_breakout_buy,
            'volume_pullback': self._volume_pullback_buy,
            'oversold_rebound': self._oversold_rebound_buy,
            'ma_bullish': self._ma_bullish_buy
        }
        
        total_weight = 0
        weighted_score = 0
        active_signals = []
        
        for strategy_name, strategy_func in strategies.items():
            strategy_config = self.config.buy_strategies.get(strategy_name, {})
            
            if not strategy_config.get('enabled', False):
                continue
                
            signal = strategy_func()
            weight = strategy_config.get('weight', 1.0)
            
            self.buy_signals[strategy_name] = {
                'signal': signal,
                'weight': weight,
                'config': strategy_config
            }
            
            if signal:
                active_signals.append(strategy_name)
                weighted_score += weight
            
            total_weight += weight
        
        # 根据组合模式决定是否买入
        return self._evaluate_buy_signals(active_signals, weighted_score, total_weight)
    
    def _evaluate_buy_signals(self, active_signals: list, weighted_score: float, total_weight: float) -> bool:
        """评估买入信号"""
        if not active_signals:
            return False
            
        mode = getattr(self.config, 'combination_mode', 'any')
        
        if mode == 'any':
            # 任一策略触发即买入
            self.buy_reason = f"策略触发: {', '.join(active_signals)}"
            return True
            
        elif mode == 'all':
            # 所有启用策略都触发才买入
            enabled_strategies = [name for name, config in getattr(self.config, 'buy_strategies', {}).items() 
                                if config.get('enabled', False)]
            if len(active_signals) == len(enabled_strategies):
                self.buy_reason = f"所有策略触发: {', '.join(active_signals)}"
                return True
                
        elif mode == 'majority':
            # 多数策略触发才买入
            enabled_strategies = [name for name, config in getattr(self.config, 'buy_strategies', {}).items() 
                                if config.get('enabled', False)]
            if len(active_signals) > len(enabled_strategies) / 2:
                self.buy_reason = f"多数策略触发: {', '.join(active_signals)}"
                return True
                
        elif mode == 'weighted_vote':
            # 权重投票
            if total_weight > 0:
                score = weighted_score / total_weight
                buy_threshold = getattr(self.config, 'buy_threshold', 0.6)
                if score >= buy_threshold:
                    self.buy_reason = f"权重投票通过 ({score:.2f}): {', '.join(active_signals)}"
                    return True
        
        return False

    def _trend_breakout_buy(self):
        """趋势突破买入"""
        try:
            current_price = self.data.close[0]
            current_volume = self.data.volume[0]
            
            # 获取策略参数
            params = self.config.buy_strategies.get('trend_breakout', {}).get('params', {})
            volume_threshold = params.get('volume_threshold', 1.5)
            price_threshold = params.get('price_threshold', 0.02)
            rsi_threshold = params.get('rsi_threshold', 50)
            
            # 安全获取指标值
            vol_ma5_val = self.vol_ma5[0] if self.vol_ma5[0] is not None else current_volume
            macd_val = self.macd.macd[0] if self.macd.macd[0] is not None else 0
            rsi_val = self.rsi[0] if self.rsi[0] is not None else 50
            
            # 计算条件
            breakout_price = self.resistance_level * (1 + price_threshold)
            price_breakout = current_price > breakout_price
            volume_target = vol_ma5_val * volume_threshold
            volume_surge = current_volume > volume_target
            momentum_ok = macd_val > 0 or rsi_val > rsi_threshold
            
            # 调试信息
            if len(self.data) % 20 == 0:
                print(f"[DEBUG] 趋势突破策略:")
                print(f"  当前价格: {current_price:.2f}, 突破价格: {breakout_price:.2f}, 价格突破: {price_breakout}")
                print(f"  当前成交量: {current_volume:.0f}, 目标成交量: {volume_target:.0f}, 成交量放大: {volume_surge}")
                print(f"  RSI: {rsi_val:.2f}, MACD: {macd_val:.4f}, 动量正常: {momentum_ok}")
            
            result = price_breakout and volume_surge and momentum_ok
            if len(self.data) % 20 == 0:
                print(f"  趋势突破策略结果: {result}")
            
            return result
        except (IndexError, TypeError, AttributeError):
            return False

    def _volume_pullback_buy(self):
        """缩量回调低吸"""
        try:
            current_price = self.data.close[0]
            current_volume = self.data.volume[0]
            
            # 获取策略参数
            params = self.config.buy_strategies.get('volume_pullback', {}).get('params', {})
            ma_deviation = params.get('ma_deviation', 0.02)
            volume_shrink_ratio = params.get('volume_shrink_ratio', 0.7)
            support_buffer = params.get('support_buffer', 1.02)
            
            # 安全获取指标值
            ma20_val = self.ma20[0] if self.ma20[0] is not None else current_price
            vol_ma5_val = self.vol_ma5[0] if self.vol_ma5[0] is not None else current_volume
            
            # 计算条件
            price_pullback = (abs(current_price - ma20_val) / ma20_val < ma_deviation or 
                             current_price > self.support_level * support_buffer)
            volume_target = vol_ma5_val * volume_shrink_ratio
            volume_shrink = current_volume < volume_target
            above_prev_low = current_price > self.support_level
            
            # 调试信息
            if len(self.data) % 20 == 0:
                print(f"[DEBUG] 缩量回调策略:")
                print(f"  当前价格: {current_price:.2f}, MA20: {ma20_val:.2f}, 价格回调: {price_pullback}")
                print(f"  当前成交量: {current_volume:.0f}, 目标成交量: {volume_target:.0f}, 成交量缩量: {volume_shrink}")
                print(f"  支撑位: {self.support_level:.2f}, 高于支撑: {above_prev_low}")
            
            result = price_pullback and volume_shrink and above_prev_low
            if len(self.data) % 20 == 0:
                print(f"  缩量回调策略结果: {result}")
            
            return result
        except (IndexError, TypeError, AttributeError, ZeroDivisionError):
            return False

    def _oversold_rebound_buy(self):
        """超卖反弹买入"""
        try:
            current_price = self.data.close[0]
            prev_price = self.data.close[-1]
            current_volume = self.data.volume[0]
            prev_volume = self.data.volume[-1]
            
            # 获取策略参数
            params = self.config.buy_strategies.get('oversold_rebound', {}).get('params', {})
            rsi_oversold = params.get('rsi_oversold', 30)
            stoch_oversold = params.get('stoch_oversold', 20)
            shadow_ratio = params.get('shadow_ratio', 0.02)
            volume_increase_ratio = params.get('volume_increase_ratio', 1.2)
            
            # 安全获取指标值
            rsi_val = self.rsi[0] if self.rsi[0] is not None else 50
            stoch_val = self.stoch.percK[0] if self.stoch.percK[0] is not None else 50
            
            # 计算条件
            oversold = rsi_val < rsi_oversold or stoch_val < stoch_oversold
            long_lower_shadow = (current_price - self.data.low[0]) / current_price > shadow_ratio
            bullish_candle = current_price > prev_price
            volume_target = prev_volume * volume_increase_ratio
            volume_increase = current_volume > volume_target
            
            # 调试信息
            if len(self.data) % 20 == 0:
                print(f"[DEBUG] 超卖反弹策略:")
                print(f"  RSI: {rsi_val:.2f}, Stoch: {stoch_val:.2f}, 超卖: {oversold}")
                print(f"  下影线比例: {(current_price - self.data.low[0]) / current_price:.3f}, 长下影线: {long_lower_shadow}")
                print(f"  当前价格: {current_price:.2f}, 前日价格: {prev_price:.2f}, 阳线: {bullish_candle}")
                print(f"  当前成交量: {current_volume:.0f}, 目标成交量: {volume_target:.0f}, 成交量放大: {volume_increase}")
            
            result = oversold and long_lower_shadow and bullish_candle and volume_increase
            if len(self.data) % 20 == 0:
                print(f"  超卖反弹策略结果: {result}")
            
            return result
        except (IndexError, TypeError, AttributeError, ZeroDivisionError):
            return False

    def _ma_bullish_buy(self):
        """均线多头排列买入"""
        try:
            current_price = self.data.close[0]
            
            # 获取策略参数
            params = self.config.buy_strategies.get('ma_bullish', {}).get('params', {})
            require_price_above_ma = params.get('require_price_above_ma', True)
            require_macd_bullish = params.get('require_macd_bullish', True)
            ma_buffer = params.get('ma_buffer', 0.0)
            
            # 安全获取指标值
            ma5_val = self.ma5[0] if self.ma5[0] is not None else current_price
            ma10_val = self.ma10[0] if self.ma10[0] is not None else current_price
            ma20_val = self.ma20[0] if self.ma20[0] is not None else current_price
            macd_val = self.macd.macd[0] if self.macd.macd[0] is not None else 0
            signal_val = self.macd.signal[0] if self.macd.signal[0] is not None else 0
            prev_macd_val = self.macd.macd[-1] if self.macd.macd[-1] is not None else 0
            
            # 计算条件
            ma_bullish = ma5_val > ma10_val * (1 + ma_buffer) > ma20_val * (1 + ma_buffer)
            price_above_ma5 = current_price > ma5_val if require_price_above_ma else True
            macd_bullish = (macd_val > signal_val and macd_val > prev_macd_val) if require_macd_bullish else True
            
            # 调试信息
            if len(self.data) % 20 == 0:
                print(f"[DEBUG] 均线多头策略:")
                print(f"  MA5: {ma5_val:.2f}, MA10: {ma10_val:.2f}, MA20: {ma20_val:.2f}, 多头排列: {ma_bullish}")
                print(f"  当前价格: {current_price:.2f}, 价格高于MA5: {price_above_ma5}")
                print(f"  MACD: {macd_val:.4f}, Signal: {signal_val:.4f}, MACD多头: {macd_bullish}")
            
            result = ma_bullish and price_above_ma5 and macd_bullish
            if len(self.data) % 20 == 0:
                print(f"  均线多头策略结果: {result}")
            
            return result
        except (IndexError, TypeError, AttributeError):
            return False

    def _execute_buy(self):
        """执行买入"""
        risk_amount = self.broker.getcash() * self.params.risk_percent
        size = risk_amount / self.data.close[0]
        order = self.buy(size=size)
        self.buy_count += 1
        print(f"[TRADE] 买入订单: 数量={size:.0f}, 金额={risk_amount:.2f}, 原因={getattr(self, 'buy_reason', '未知')}")
        return order

    def _check_sell_conditions(self):
        """检查卖出条件 - 支持策略组合"""
        # 重置信号记录
        self.sell_signals = {}
        
        # 计算各策略信号
        strategies = {
            'high_volume_stagnation': self._high_volume_stagnation_sell,
            'support_break': self._support_break_sell,
            'weak_rebound': self._weak_rebound_sell,
            'overheated': self._overheated_sell
        }
        
        total_weight = 0
        weighted_score = 0
        active_signals = []
        
        for strategy_name, strategy_func in strategies.items():
            strategy_config = getattr(self.config, 'sell_strategies', {}).get(strategy_name, {})
            
            if not strategy_config.get('enabled', True):  # 默认启用
                continue
                
            signal = strategy_func()
            weight = strategy_config.get('weight', 1.0)
            
            self.sell_signals[strategy_name] = {
                'signal': signal,
                'weight': weight,
                'config': strategy_config
            }
            
            if signal:
                active_signals.append(strategy_name)
                weighted_score += weight
            
            total_weight += weight
        
        # 根据组合模式决定是否卖出
        return self._evaluate_sell_signals(active_signals, weighted_score, total_weight)
    
    def _evaluate_sell_signals(self, active_signals: list, weighted_score: float, total_weight: float) -> str:
        """评估卖出信号"""
        if not active_signals:
            return ""
            
        mode = getattr(self.config, 'combination_mode', 'any')
        
        if mode == 'any':
            # 任一策略触发即卖出
            return f"策略触发: {', '.join(active_signals)}"
            
        elif mode == 'all':
            # 所有启用策略都触发才卖出
            enabled_strategies = [name for name, config in getattr(self.config, 'sell_strategies', {}).items() 
                                if config.get('enabled', True)]
            if len(active_signals) == len(enabled_strategies):
                return f"所有策略触发: {', '.join(active_signals)}"
                
        elif mode == 'majority':
            # 多数策略触发才卖出
            enabled_strategies = [name for name, config in getattr(self.config, 'sell_strategies', {}).items() 
                                if config.get('enabled', True)]
            if len(active_signals) > len(enabled_strategies) / 2:
                return f"多数策略触发: {', '.join(active_signals)}"
                
        elif mode == 'weighted_vote':
            # 权重投票
            if total_weight > 0:
                score = weighted_score / total_weight
                sell_threshold = getattr(self.config, 'sell_threshold', 0.6)
                if score >= sell_threshold:
                    return f"权重投票通过 ({score:.2f}): {', '.join(active_signals)}"
        
        return ""

    def _high_volume_stagnation_sell(self):
        """高位放量滞涨卖出"""
        try:
            current_price = self.data.close[0]
            current_volume = self.data.volume[0]
            
            # 获取策略参数
            params = self.config.sell_strategies.get('high_volume_stagnation', {}).get('params', {})
            high_threshold = params.get('high_threshold', 0.99)
            shadow_ratio = params.get('shadow_ratio', 0.02)
            volume_surge_ratio = params.get('volume_surge_ratio', 1.5)
            rsi_overbought = params.get('rsi_overbought', 70)
            
            # 安全获取指标值
            vol_ma5_val = self.vol_ma5[0] if self.vol_ma5[0] is not None else current_volume
            rsi_val = self.rsi[0] if self.rsi[0] is not None else 50
            
            price_new_high = current_price >= self.last_high * high_threshold
            upper_shadow = (self.data.high[0] - current_price) / current_price > shadow_ratio
            volume_surge = current_volume > vol_ma5_val * volume_surge_ratio
            rsi_overbought_signal = rsi_val > rsi_overbought
            
            return price_new_high and upper_shadow and volume_surge and rsi_overbought_signal
        except (IndexError, TypeError, AttributeError, ZeroDivisionError):
            return False

    def _support_break_sell(self):
        """跌破支撑止损"""
        try:
            current_price = self.data.close[0]
            current_volume = self.data.volume[0]
            
            # 获取策略参数
            params = self.config.sell_strategies.get('support_break', {}).get('params', {})
            support_buffer = params.get('support_buffer', 1.02)
            volume_surge_ratio = params.get('volume_surge_ratio', 1.2)
            require_macd_bearish = params.get('require_macd_bearish', True)
            
            # 安全获取指标值
            ma20_val = self.ma20[0] if self.ma20[0] is not None else current_price
            vol_ma5_val = self.vol_ma5[0] if self.vol_ma5[0] is not None else current_volume
            macd_val = self.macd.macd[0] if self.macd.macd[0] is not None else 0
            signal_val = self.macd.signal[0] if self.macd.signal[0] is not None else 0
            
            price_break = (current_price < ma20_val or 
                          current_price < self.support_level * support_buffer)
            volume_surge = current_volume > vol_ma5_val * volume_surge_ratio
            macd_bearish = (macd_val < signal_val or macd_val < 0) if require_macd_bearish else True
            
            return price_break and volume_surge and macd_bearish
        except (IndexError, TypeError, AttributeError):
            return False

    def _weak_rebound_sell(self):
        """缩量反弹无力卖出"""
        try:
            current_price = self.data.close[0]
            current_volume = self.data.volume[0]
            
            # 获取策略参数
            params = self.config.sell_strategies.get('weak_rebound', {}).get('params', {})
            high_threshold = params.get('high_threshold', 0.95)
            volume_weak_ratio = params.get('volume_weak_ratio', 1.0)
            max_rebound_days = params.get('max_rebound_days', 3)
            
            # 安全获取指标值
            vol_ma5_val = self.vol_ma5[0] if self.vol_ma5[0] is not None else current_volume
            
            price_below_high = current_price < self.last_high * high_threshold
            volume_weak = current_volume < vol_ma5_val * volume_weak_ratio
            
            if current_price > self.data.close[-1]:
                self.rebound_days += 1
            else:
                self.rebound_days = 0
            
            rebound_too_long = self.rebound_days > max_rebound_days
            
            return price_below_high and volume_weak and rebound_too_long
        except (IndexError, TypeError, AttributeError):
            return False

    def _overheated_sell(self):
        """情绪过热卖出"""
        try:
            # 获取策略参数
            params = self.config.sell_strategies.get('overheated', {}).get('params', {})
            rsi_overheated_threshold = params.get('rsi_overheated_threshold', 75)
            consecutive_days = params.get('consecutive_days', 3)
            
            # 安全获取指标值
            rsi_val = self.rsi[0] if self.rsi[0] is not None else 50
            
            rsi_overheated = rsi_val > rsi_overheated_threshold
            
            # 检查连续上涨天数
            consecutive_gains = True
            for i in range(consecutive_days):
                if i + 1 >= len(self.data.close) or self.data.close[-i] <= self.data.close[-(i+1)]:
                    consecutive_gains = False
                    break
            
            return rsi_overheated and consecutive_gains
        except (IndexError, TypeError, AttributeError):
            return False

    def _execute_sell(self, reason):
        """执行卖出"""
        order = self.close()
        self.sell_count += 1
        self.rebound_days = 0
        print(f"[TRADE] 卖出订单: 原因={reason}")
        return order

class TradingBacktestAgent:
    """交易回测智能体"""
    
    def __init__(self, llm_provider: str, api_key: str, data_source: str = 'akshare'):
        self.llm_provider = llm_provider
        self.api_key = api_key
        # 数据源：'akshare' 或 'tushare'
        self.data_source = (data_source or 'akshare').lower()
        self.llm = self._initialize_llm()
        
        # 初始化Tushare
        if self.data_source == 'tushare' and config.tushare_token:
            ts.set_token(config.tushare_token)
        
        # 创建输出目录
        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(config.reports_dir, exist_ok=True)
    
    def _initialize_llm(self):
        """初始化大模型"""
        if not self.api_key or self.api_key.strip() == "":
            raise ValueError("API密钥不能为空，请在侧边栏配置API密钥")
        
        if self.llm_provider == "DeepSeek":
            return DeepSeekLLM(api_key=self.api_key)
        else:
            # 可以扩展其他模型
            return DeepSeekLLM(api_key=self.api_key)
    
    def get_stock_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取股票/ETF数据，优先使用AKShare，失败时回退到Tushare，最终回退到模拟数据"""
        print(f"\n{'='*30}\n[开始获取数据] 代码: {symbol}, 日期: {start_date} to {end_date}, 首选源: {self.data_source}\n{'='*30}")

        # --- Nested functions removed ---

        # 尝试获取数据
        df = None
        
        # 1. 首选数据源
        if self.data_source == 'akshare':
            df = self._try_akshare(symbol, start_date, end_date)
        elif self.data_source == 'tushare':
            df = self._try_tushare(symbol, start_date, end_date)

        # 2. 如果首选失败，尝试备用数据源
        if df is None:
            print(f"[{symbol}] 首选数据源 {self.data_source} 获取失败，尝试备用数据源。")
            if self.data_source == 'akshare':
                df = self._try_tushare(symbol, start_date, end_date)
            elif self.data_source == 'tushare':
                df = self._try_akshare(symbol, start_date, end_date)

        # 3. 如果全部失败，生成模拟数据
        if df is None:
            print(f"[{symbol}] 所有数据源均获取失败，将生成模拟数据。")
            df = self._generate_mock_data(start_date, end_date, symbol)
            try:
                if not hasattr(df, 'attrs'):
                    df.attrs = {}
                df.attrs['is_mock'] = True
                print(f"[{symbol}] 已生成模拟数据并标记。")
            except Exception as e:
                print(f"[{symbol}] 标记模拟数据时出错: {e}")
        
        print(f"\n{'='*30}\n[数据获取结束] 代码: {symbol}\n{'='*30}\n")
        return df

    def _try_akshare(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame or None:
        if ak is None:
            print(f"[{symbol}] AKShare 未安装或导入失败，跳过。")
            return None
        
        print(f"[{symbol}] --- 尝试 AKShare ---")
        try:
            code, market = _parse_symbol(symbol)
            start_str = start_date.replace('-', '')
            end_str = end_date.replace('-', '')
            is_etf = self._is_etf_symbol(symbol)

            col_map_cn = {'date_col': '日期', 'open_col': '开盘', 'high_col': '最高', 'low_col': '最低', 'close_col': '收盘', 'vol_col': '成交量'}
            col_map_en = {'date_col': 'date', 'open_col': 'open', 'high_col': 'high', 'low_col': 'low', 'close_col': 'close', 'vol_col': 'volume'}

            if market == 'HK':
                print(f"[{symbol}] AKShare: 尝试港股接口 (代码: {code})")
                # 接口: stock_hk_hist
                df = ak.stock_hk_hist(symbol=code, start_date=start_str, end_date=end_str, adjust='qfq')
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_hk_hist', col_map_cn, symbol)
                if std_df is not None: return std_df
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_hk_hist', col_map_en, symbol)
                if std_df is not None: return std_df

            elif is_etf:
                print(f"[{symbol}] AKShare: 尝试ETF接口 (代码: {code})")
                # 接口1: fund_etf_hist_em
                df = ak.fund_etf_hist_em(symbol=code, start_date=start_date, end_date=end_date, adjust='qfq')
                std_df = _validate_and_standardize(df, 'AKShare', 'fund_etf_hist_em', col_map_cn, symbol)
                if std_df is not None: return std_df
                std_df = _validate_and_standardize(df, 'AKShare', 'fund_etf_hist_em', col_map_en, symbol)
                if std_df is not None: return std_df

                # 接口2: fund_etf_hist_sina
                print(f"[{symbol}] AKShare: 尝试ETF备用接口 fund_etf_hist_sina")
                sina_prefix = 'sh' if market == 'SH' else 'sz' if market == 'SZ' else 'sh' if code.startswith(('51','52','56','58')) else 'sz' if code.startswith(('12','15','16')) else 'sh'
                sina_symbol = f"{sina_prefix}{code}"
                df = ak.fund_etf_hist_sina(symbol=sina_symbol)
                std_df = _validate_and_standardize(df, 'AKShare', 'fund_etf_hist_sina', col_map_cn, symbol)
                if std_df is not None: return std_df
                std_df = _validate_and_standardize(df, 'AKShare', 'fund_etf_hist_sina', col_map_en, symbol)
                if std_df is not None: return std_df

            else: # A股
                print(f"[{symbol}] AKShare: 尝试A股接口 (代码: {code})")
                ak_code = ('sh' if market == 'SH' else 'sz') + code if market in ('SH', 'SZ') else ('sh' if code.startswith('6') else 'sz') + code if code and len(code) == 6 else code
                # 接口1: stock_zh_a_daily
                df = ak.stock_zh_a_daily(symbol=ak_code, start_date=start_str, end_date=end_str, adjust='qfq')
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_zh_a_daily', col_map_cn, symbol)
                if std_df is not None: return std_df
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_zh_a_daily', col_map_en, symbol)
                if std_df is not None: return std_df

                # 接口2: stock_zh_a_hist
                print(f"[{symbol}] AKShare: 尝试A股备用接口 stock_zh_a_hist")
                df = ak.stock_zh_a_hist(symbol=code, period='daily', start_date=start_str, end_date=end_str, adjust='qfq')
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_zh_a_hist', col_map_cn, symbol)
                if std_df is not None: return std_df
                std_df = _validate_and_standardize(df, 'AKShare', 'stock_zh_a_hist', col_map_en, symbol)
                if std_df is not None: return std_df
        
        except Exception as e:
            print(f"[{symbol}] AKShare 接口调用时发生意外错误: {e}")
            import traceback
            print(traceback.format_exc())

        print(f"[{symbol}] --- AKShare 所有尝试失败 ---")
        return None

    def _try_tushare(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame or None:
        if not config.tushare_token:
            print(f"[{symbol}] Tushare Token 未配置，跳过。")
            return None
            
        print(f"[{symbol}] --- 尝试 Tushare ---")
        pro = ts.pro_api()
        is_etf = self._is_etf_symbol(symbol)
        start_no_dash = start_date.replace('-', '')
        end_no_dash = end_date.replace('-', '')
        
        col_map = {'date_col': 'trade_date', 'open_col': 'open', 'high_col': 'high', 'low_col': 'low', 'close_col': 'close', 'vol_col': 'vol'}

        try:
            if 'HK' in symbol:
                print(f"[{symbol}] Tushare: 尝试港股接口 (代码: {symbol})")
                df = pro.hk_daily(ts_code=symbol, start_date=start_no_dash, end_date=end_no_dash)
                std_df = _validate_and_standardize(df, 'Tushare', 'hk_daily', col_map, symbol)
                if std_df is not None: return std_df

            elif is_etf:
                print(f"[{symbol}] Tushare: 尝试ETF接口 (代码: {symbol})")
                # 接口1: daily (更通用)
                df = pro.daily(ts_code=symbol, start_date=start_no_dash, end_date=end_no_dash)
                std_df = _validate_and_standardize(df, 'Tushare', 'daily', col_map, symbol)
                if std_df is not None: return std_df

                # 接口2: fund_daily
                print(f"[{symbol}] Tushare: 尝试ETF备用接口 fund_daily")
                df = pro.fund_daily(ts_code=symbol, start_date=start_no_dash, end_date=end_no_dash)
                std_df = _validate_and_standardize(df, 'Tushare', 'fund_daily', col_map, symbol)
                if std_df is not None: return std_df

            else: # A股及其他
                print(f"[{symbol}] Tushare: 尝试通用日线接口 (代码: {symbol})")
                df = pro.daily(ts_code=symbol, start_date=start_no_dash, end_date=end_no_dash)
                std_df = _validate_and_standardize(df, 'Tushare', 'daily', col_map, symbol)
                if std_df is not None: return std_df

        except Exception as e:
            print(f"[{symbol}] Tushare 接口调用时发生意外错误: {e}")
            import traceback
            print(traceback.format_exc())
            
        print(f"[{symbol}] --- Tushare 所有尝试失败 ---")
        return None

    
    def _is_etf_symbol(self, symbol: str) -> bool:
        """判断是否为ETF/基金代码"""
        # ETF通常以5开头(上海)或1开头(深圳)，且为6位数字
        if '.' in symbol:
            code, market = symbol.split('.')
            
            # 上海ETF: 51xxxx.SH, 52xxxx.SH等
            if market == 'SH' and len(code) == 6:
                if code.startswith(('51', '52', '56', '58')):
                    return True
            
            # 深圳ETF: 15xxxx.SZ, 16xxxx.SZ等  
            elif market == 'SZ' and len(code) == 6:
                if code.startswith(('15', '16', '12')):
                    return True
        
        return False
    
    def _generate_mock_data(self, start_date: str, end_date: str, symbol: str = None) -> pd.DataFrame:
        """生成模拟数据"""
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        dates = [d for d in dates if d.weekday() < 5]  # 只保留工作日
        
        # 为不同的股票代码生成不同的随机种子
        if symbol:
            # 使用股票代码的哈希值作为种子，确保每个股票的数据都不同但可重复
            seed = hash(symbol) % (2**32)
        else:
            seed = 42
        np.random.seed(seed)
        
        n = len(dates)
        
        # 根据不同的ETF类型设置不同的参数
        if symbol:
            if '511' in symbol:  # 债券ETF
                base_price = 100.0
                volatility = 0.005  # 低波动率
                drift = 0.0002  # 小幅上涨
            elif '512' in symbol or '516' in symbol:  # 行业ETF
                base_price = 1.5
                volatility = 0.025  # 高波动率
                drift = 0.001
            elif '510' in symbol:  # 指数ETF
                base_price = 4.5
                volatility = 0.015  # 中等波动率
                drift = 0.0008
            elif '518' in symbol:  # 商品ETF
                base_price = 3.8
                volatility = 0.02
                drift = 0.0005
            else:
                base_price = 2.5
                volatility = 0.018
                drift = 0.0006
        else:
            base_price = 20.0
            volatility = 0.02
            drift = 0.001
        
        # 生成价格数据
        returns = np.random.normal(drift, volatility, n)
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        # 生成OHLC数据
        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            daily_volatility = volatility * 0.5
            high = close * (1 + abs(np.random.normal(0, daily_volatility)))
            low = close * (1 - abs(np.random.normal(0, daily_volatility)))
            open_price = prices[i-1] if i > 0 else close
            
            # 根据ETF类型调整成交量
            if symbol and '511' in symbol:  # 债券ETF成交量较小
                volume = np.random.randint(50000, 300000)
            else:
                volume = np.random.randint(100000, 1000000)
            
            data.append({
                'datetime': date,
                'open': open_price,
                'high': max(open_price, high, close),
                'low': min(open_price, low, close),
                'close': close,
                'volume': volume
            })
        
        df = pd.DataFrame(data)
        df = df.set_index('datetime')
        return df
    
    def run_single_backtest(self, symbol: str, start_date: str, end_date: str, 
                           initial_capital: float, commission: float, risk_percent: float,
                           strategy_config: str = 'balanced',
                           risk_free_annual_rate: float = 0.0) -> Dict:
        """运行单个资产的回测"""
        try:
            # 获取数据
            data = self.get_stock_data(symbol, start_date, end_date)
            used_mock = bool(getattr(data, 'attrs', {}).get('is_mock', False))
            
            if data.empty:
                return {"error": f"无法获取 {symbol} 的数据"}
            
            # 创建Backtrader引擎
            cerebro = bt.Cerebro()
            
            # 添加策略
            cerebro.addstrategy(TradingStrategy, risk_percent=risk_percent, strategy_config=strategy_config)
            
            # 添加数据
            data_feed = bt.feeds.PandasData(dataname=data)
            cerebro.adddata(data_feed)
            
            # 设置初始资金和手续费
            cerebro.broker.setcash(initial_capital)
            cerebro.broker.setcommission(commission=commission)
            
            # 添加分析器
            cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
            # 使用年化夏普比率分析器，并设置无风险年化收益率与时间周期
            cerebro.addanalyzer(
                bt.analyzers.SharpeRatio_A, _name='sharpe',
                timeframe=bt.TimeFrame.Days, annualize=True,
                riskfreerate=risk_free_annual_rate
            )
            cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
            cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
            
            # 运行回测
            results = cerebro.run()
            strategy = results[0]
            
            # 获取分析结果
            returns_analyzer = strategy.analyzers.returns.get_analysis()
            sharpe_analyzer = strategy.analyzers.sharpe.get_analysis()
            drawdown_analyzer = strategy.analyzers.drawdown.get_analysis()
            trades_analyzer = strategy.analyzers.trades.get_analysis()
            
            # 计算结果
            final_value = cerebro.broker.getvalue()
            total_return = final_value - initial_capital
            return_rate = (total_return / initial_capital) * 100
            
            # 安全获取分析器数据，避免NoneType错误
            def safe_get(analyzer_data, *keys, default=0):
                """安全获取嵌套字典值，避免NoneType错误"""
                try:
                    result = analyzer_data
                    for key in keys:
                        if result is None:
                            return default
                        result = result.get(key, default)
                    return result if result is not None else default
                except (AttributeError, TypeError):
                    return default
            
            # 生成图表
            chart_path = self._generate_chart(cerebro, symbol, data)
            
            return {
                "symbol": symbol,
                "initial_capital": initial_capital,
                "final_capital": final_value,
                "total_return": total_return,
                "return_rate": return_rate,
                "sharpe_ratio": safe_get(sharpe_analyzer, 'sharperatio', default=0.0),
                "max_drawdown": safe_get(drawdown_analyzer, 'max', 'drawdown', default=0.0),
                "total_trades": safe_get(trades_analyzer, 'total', 'total', default=0),
                "winning_trades": safe_get(trades_analyzer, 'won', 'total', default=0),
                "losing_trades": safe_get(trades_analyzer, 'lost', 'total', default=0),
                "chart_path": chart_path,
                "data": data,
                "used_simulated_data": used_mock,
                "data_source": self.data_source
            }
            
        except Exception as e:
            return {"error": f"回测 {symbol} 时发生错误: {str(e)}"}
    
    def _generate_chart(self, cerebro, symbol: str, data: pd.DataFrame) -> str:
        """生成回测图表"""
        try:
            # 创建图表
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
            
            # 价格图表
            ax1.plot(data.index, data['close'], label='收盘价', linewidth=1)
            ax1.plot(data.index, data['close'].rolling(5).mean(), label='MA5', alpha=0.7)
            ax1.plot(data.index, data['close'].rolling(20).mean(), label='MA20', alpha=0.7)
            ax1.set_title(f'{symbol} 价格走势图', fontsize=14, fontweight='bold')
            ax1.set_ylabel('价格')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 成交量图表
            ax2.bar(data.index, data['volume'], alpha=0.6, color='orange')
            ax2.set_title('成交量', fontsize=12)
            ax2.set_ylabel('成交量')
            ax2.set_xlabel('日期')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # 确保渲染器可用
            fig.canvas.draw()
            
            # 保存图表
            chart_path = os.path.join(config.output_dir, f'{symbol}_backtest.png')
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return chart_path
            
        except Exception as e:
            print(f"生成图表失败: {e}")
            return ""
    
    def generate_excel_report(self, results: List[Dict], output_path: str):
        """生成Excel报告"""
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # 汇总表
                summary_data = []
                for result in results:
                    if 'error' not in result:
                        summary_data.append({
                            '资产代码': result['symbol'],
                            '初始资金': result['initial_capital'],
                            '最终资金': result['final_capital'],
                            '总收益': result['total_return'],
                            '收益率(%)': result['return_rate'],
                            '夏普比率': result['sharpe_ratio'],
                            '最大回撤(%)': result['max_drawdown'],
                            '总交易次数': result['total_trades'],
                            '盈利交易': result['winning_trades'],
                            '亏损交易': result['losing_trades']
                        })
                
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='回测汇总', index=False)
                
                # 详细数据表
                for result in results:
                    if 'error' not in result and 'data' in result:
                        data = result['data'].copy()
                        data.to_excel(writer, sheet_name=f"{result['symbol']}_数据")
            
            return True
            
        except Exception as e:
            print(f"生成Excel报告失败: {e}")
            return False
    
    def generate_ai_report(self, results: List[Dict]) -> str:
        """使用AI生成分析报告"""
        try:
            print("开始生成AI报告...")
            print(f"接收到的结果数量: {len(results)}")
            
            # 准备数据摘要
            summary_text = "回测结果摘要:\n"
            total_assets = len([r for r in results if 'error' not in r])
            
            print(f"有效资产数量: {total_assets}")
            
            if total_assets == 0:
                print("无有效回测结果")
                return "无有效回测结果，无法生成报告。"
            
            for result in results:
                if 'error' not in result:
                    summary_text += f"""
资产: {result['symbol']}
- 收益率: {result['return_rate']:.2f}%
- 夏普比率: {result['sharpe_ratio']:.2f}
- 最大回撤: {result['max_drawdown']:.2f}%
- 交易次数: {result['total_trades']}
- 胜率: {result['winning_trades']/(result['total_trades'] or 1)*100:.1f}%
"""
            
            print(f"准备的摘要文本长度: {len(summary_text)}")
            
            # 创建提示模板
            prompt_template = PromptTemplate(
                input_variables=["summary"],
                template="""
作为一名专业的量化分析师，请基于以下回测结果生成一份详细的分析报告：

{summary}

请从以下几个方面进行分析：
1. 整体表现评估
2. 风险收益分析
3. 策略有效性评价
4. 改进建议
5. 投资建议

报告应该专业、客观，包含具体的数据分析和合理的投资建议。
"""
            )
            
            print("创建LLM链...")
            # 使用现代的RunnableSequence模式
            chain = prompt_template | self.llm
            
            print("开始调用LLM生成报告...")
            # 生成报告
            report = chain.invoke({"summary": summary_text})
            
            print(f"AI报告生成成功，长度: {len(report)}")
            return report
            
        except Exception as e:
            error_msg = f"AI报告生成失败: {str(e)}"
            print(error_msg)
            import traceback
            print(f"详细错误信息: {traceback.format_exc()}")
            return error_msg
    
    def run_backtest(self, assets: List[str], start_date: str, end_date: str,
                    initial_capital: float, commission: float, risk_percent: float,
                    strategy_config: str = 'balanced',
                    risk_free_annual_rate: float = 0.0) -> Dict:
        """运行多资产回测"""
        results = []
        charts = []
        
        # 对每个资产进行回测
        for asset in assets:
            result = self.run_single_backtest(
                asset, start_date, end_date, initial_capital, commission, risk_percent, strategy_config,
                risk_free_annual_rate
            )
            results.append(result)
            
            if 'chart_path' in result and result['chart_path']:
                charts.append(result['chart_path'])
        
        # 生成Excel报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_path = os.path.join(config.reports_dir, f"backtest_report_{timestamp}.xlsx")
        self.generate_excel_report(results, excel_path)
        
        # 生成AI分析报告
        ai_report = self.generate_ai_report(results)
        
        # 计算汇总统计
        valid_results = [r for r in results if 'error' not in r]
        if valid_results:
            avg_return = np.mean([r['return_rate'] for r in valid_results])
            total_trades = sum([r['total_trades'] for r in valid_results])
            avg_sharpe = np.mean([r['sharpe_ratio'] for r in valid_results])
            avg_drawdown = np.mean([r.get('max_drawdown', 0) for r in valid_results])
            used_simulated_any = any([r.get('used_simulated_data', False) for r in valid_results])
            
            summary = {
                'initial_capital': initial_capital,
                'final_capital': initial_capital * (1 + avg_return/100),
                'total_return': initial_capital * avg_return/100,
                'return_rate': avg_return,
                'total_assets': len(valid_results),
                'total_trades': total_trades,
                'avg_sharpe': avg_sharpe,
                'avg_drawdown': avg_drawdown,
                'used_simulated_data': used_simulated_any,
                'data_source': self.data_source
            }
        else:
            summary = {}
        
        return {
            'summary': summary,
            'results': results,
            'charts': charts,
            'excel_reports': [excel_path] if os.path.exists(excel_path) else [],
            'ai_report': ai_report
        }
