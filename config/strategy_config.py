#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
策略配置文件
定义可配置的买入卖出策略参数
"""

from typing import Dict, List, Any
from dataclasses import dataclass, field

@dataclass
class StrategyConfig:
    """策略配置类"""
    
    # 基础参数
    risk_percent: float = 0.02
    lookback_period: int = 20
    
    # 买入策略配置
    buy_strategies: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'trend_breakout': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'volume_threshold': 1.5,  # 成交量阈值倍数
                'price_threshold': 0.02,  # 价格突破阈值
                'rsi_upper': 70,          # RSI上限
                'macd_threshold': 0       # MACD阈值
            }
        },
        'volume_pullback': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'pullback_ratio': 0.95,   # 回调比例
                'volume_ratio': 0.8,      # 成交量比例
                'ma20_support': True      # MA20支撑
            }
        },
        'oversold_rebound': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'rsi_threshold': 30,      # RSI超卖阈值
                'stoch_threshold': 20,    # 随机指标阈值
                'volume_confirm': True    # 成交量确认
            }
        },
        'ma_bullish': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'ma5_ma10_cross': True,   # MA5上穿MA10
                'ma10_ma20_cross': True,  # MA10上穿MA20
                'macd_bullish': True,     # MACD多头
                'volume_confirm': True    # 成交量确认
            }
        }
    })
    
    # 卖出策略配置
    sell_strategies: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'high_volume_stagnation': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'volume_threshold': 2.0,  # 成交量阈值倍数
                'price_stagnation': 0.01, # 价格停滞阈值
                'rsi_threshold': 70       # RSI阈值
            }
        },
        'support_break': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'support_break_ratio': 0.98,  # 支撑破位比例
                'volume_confirm': True,       # 成交量确认
                'macd_bearish': True         # MACD空头确认
            }
        },
        'weak_rebound': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'price_threshold': 0.95,  # 价格阈值
                'rebound_days': 3,        # 反弹天数
                'volume_weak': True       # 缩量确认
            }
        },
        'overheated': {
            'enabled': True,
            'weight': 1.0,
            'params': {
                'rsi_threshold': 75,      # RSI过热阈值
                'consecutive_days': 3     # 连续上涨天数
            }
        }
    })
    
    # 策略组合模式
    combination_mode: str = 'weighted_vote'  # 'any', 'all', 'weighted_vote', 'majority'
    
    # 买入阈值（用于weighted_vote模式）
    buy_threshold: float = 0.3  # 降低阈值，使买入条件更容易满足
    sell_threshold: float = 0.6

# 预定义策略配置
STRATEGY_PRESETS = {
    'conservative': StrategyConfig(
        risk_percent=0.01,
        buy_threshold=0.8,
        sell_threshold=0.5,
        buy_strategies={
            'trend_breakout': {
                'enabled': True,
                'weight': 0.5,
                'params': {
                    'volume_threshold': 2.0,
                    'price_threshold': 0.03,
                    'rsi_upper': 65,
                    'macd_threshold': 0
                }
            },
            'volume_pullback': {
                'enabled': True,
                'weight': 1.0,
                'params': {
                    'pullback_ratio': 0.92,
                    'volume_ratio': 0.7,
                    'ma20_support': True
                }
            },
            'oversold_rebound': {
                'enabled': False,
                'weight': 0.0,
                'params': {}
            },
            'ma_bullish': {
                'enabled': True,
                'weight': 0.8,
                'params': {
                    'ma5_ma10_cross': True,
                    'ma10_ma20_cross': True,
                    'macd_bullish': True,
                    'volume_confirm': True
                }
            }
        }
    ),
    
    'aggressive': StrategyConfig(
        risk_percent=0.03,
        buy_threshold=0.4,
        sell_threshold=0.7,
        buy_strategies={
            'trend_breakout': {
                'enabled': True,
                'weight': 1.5,
                'params': {
                    'volume_threshold': 1.2,
                    'price_threshold': 0.015,
                    'rsi_upper': 75,
                    'macd_threshold': -0.01
                }
            },
            'volume_pullback': {
                'enabled': True,
                'weight': 1.0,
                'params': {
                    'pullback_ratio': 0.97,
                    'volume_ratio': 0.9,
                    'ma20_support': False
                }
            },
            'oversold_rebound': {
                'enabled': True,
                'weight': 1.2,
                'params': {
                    'rsi_threshold': 35,
                    'stoch_threshold': 25,
                    'volume_confirm': False
                }
            },
            'ma_bullish': {
                'enabled': True,
                'weight': 1.0,
                'params': {
                    'ma5_ma10_cross': True,
                    'ma10_ma20_cross': False,
                    'macd_bullish': True,
                    'volume_confirm': False
                }
            }
        }
    ),
    
    'balanced': StrategyConfig()  # 使用默认配置
}

def get_strategy_config(preset_name: str = 'balanced') -> StrategyConfig:
    """获取策略配置"""
    return STRATEGY_PRESETS.get(preset_name, STRATEGY_PRESETS['balanced'])

def create_custom_config(**kwargs) -> StrategyConfig:
    """创建自定义策略配置"""
    config = StrategyConfig()
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config