# 基本买入/卖出策略总结

本文总结项目中的核心交易策略框架与买卖规则，基于 `agents/trading_agent.py` 与 `config/strategy_config.py` 的实现。

## 策略框架
- 策略类：`TradingStrategy`
- 关键参数：
  - `risk_percent`：每笔交易风险资金比例，默认 0.02（2%）
  - `lookback_period`：回看区间长度，默认 20
  - `strategy_config`：买卖策略开关、权重与阈值配置（如 `balanced`）
- 技术指标：`SMA(5/10/20)`、`RSI(14)`、`Stochastic(14)`、`MACD`、`BollingerBands(20, 2)`、`成交量MA5`
- 状态追踪：`resistance_level`、`support_level`、`rebound_days` 等

## 买入策略（启用与权重由配置控制）
策略在 `_check_buy_conditions` 中组合评估，具体信号由以下函数提供：

1. 趋势突破（`_trend_breakout_buy`）
   - 条件：
     - 价格突破阻力位（`current_price > resistance_level * (1 + price_threshold)`，默认 `price_threshold≈0.02`）
     - 成交量放大（`current_volume > vol_ma5 * volume_threshold`，默认 `volume_threshold≈1.5`）
     - 动能确认（`MACD>0` 或 `RSI>rsi_threshold`，示例阈值 `RSI>50`）

2. 缩量回调（`volume_pullback` 配置项）
   - 典型设定（见 `strategy_config`）：
     - 回调比例（`pullback_ratio≈0.95`）至均线附近（`MA20`）
     - 成交量萎缩（`volume_ratio≈0.8`）
     - `MA20` 支撑（`ma20_support=True`）

3. 超卖反弹（`oversold_rebound` 配置项）
   - 典型设定：
     - RSI 超卖阈值（`rsi_threshold≈30`）或随机指标超卖（`stoch_threshold≈20`）
     - 成交量确认（`volume_confirm=True`）

4. 均线多头（`ma_bullish` 配置项）
   - 典型设定：
     - `MA5` 上穿 `MA10`（`ma5_ma10_cross=True`）
     - `MA10` 上穿 `MA20`（`ma10_ma20_cross=True`）
     - MACD 金叉辅助确认

## 卖出策略（启用与权重由配置控制）
策略在 `_check_sell_conditions` 中组合评估，具体信号由以下函数提供：

1. 高位滞涨（`_high_volume_stagnation_sell`）
   - 典型含义：创新高但实体走弱、上影线且量能放大（具体实现结合价格形态与量能特征）

2. 支撑破位（`_support_break_sell`）
   - 典型含义：重要支撑位失守并伴随放量（结合 `support_level` 与成交量）

3. 反弹无力（`_weak_rebound_sell`）
   - 典型含义：反弹过程中量能不足、持续时间过长（结合 `rebound_days` 与量能）

4. 情绪过热（`_overheated_sell`）
   - 条件（代码实现可见）：
     - `RSI > rsi_overheated_threshold`（默认约 75）
     - 最近若干天（默认 3 天）连续上涨（逐日价格比较）

## 组合判定模式
- `combination_mode`（买卖共用）：
  - `any`：任一策略触发即执行
  - `all`：所有启用策略均触发才执行
  - `majority`：多数策略触发才执行
  - `weighted_vote`：按权重计算得分，达到阈值（`buy_threshold`/`sell_threshold`，默认约 0.6）才执行

## 仓位与下单
- 买入执行（`_execute_buy`）：
  - 风险金额 `risk_amount = broker.getcash() * risk_percent`
  - 下单数量 `size = risk_amount / close`
  - 调用 `buy(size=size)` 下单，并记录原因
- 卖出执行（`_execute_sell`）：
  - 调用 `close()` 平仓，并记录原因

## 绩效分析与风控度量
- 回测分析器：
  - `Returns`：收益分析
  - `SharpeRatio_A`：年化夏普率（`annualize=True`，可设无风险年化收益率）
  - `DrawDown`：回撤分析（最大回撤等）
  - `TradeAnalyzer`：交易次数与胜率等
- 多资产汇总（见 `run_backtest`）：
  - 平均收益率（`avg_return`）、总交易数（`total_trades`）
  - 平均夏普（`avg_sharpe`）、平均最大回撤（`avg_drawdown`）

## 说明
- 买卖信号的启用、权重与具体参数均可通过 `StrategyConfig` 灵活配置。
- 无风险年化收益率默认采用 `1.5%`，用于夏普率计算与展示一致的百分号格式。