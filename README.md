# 量化交易回测系统

一个基于Streamlit和LangChain的智能量化交易回测平台，支持多资产回测、AI分析报告生成等功能。
作者：金融街小电驴（微信公众号）
## 功能特性

### 🔄 交易回测智能体
- **多资产回测**: 支持同时回测多个股票资产
- **智能策略**: 实现了复杂的买卖策略，包括：
  - 趋势突破买入
  - 缩量回调低吸
  - 超卖反弹买入
  - 均线多头排列买入
  - 高位放量滞涨卖出
  - 跌破支撑止损
  - 缩量反弹无力卖出
  - 情绪过热卖出
- **技术指标**: 集成多种技术指标（RSI、MACD、布林带、随机指标等）
- **风险控制**: 支持单笔风险比例设置
- **图表生成**: 自动生成价格走势图和成交量图
- **Excel报告**: 生成详细的回测数据Excel文件
- **AI分析**: 使用大模型生成专业的回测分析报告

### 🤖 大模型集成
- **多模型支持**: 支持DeepSeek、OpenAI、Anthropic、Google、千问等多种大模型
- **智能分析**: AI自动分析回测结果并生成专业报告
- **API管理**: 安全的API密钥管理


### 📈 预配置ETF资产
- **可转债ETF** (123058.SZ)
- **军工ETF** (512660.SH)
- **沪深300ETF** (510300.SH)
- **信用债ETF** (511260.SH)
- **30年国债ETF** (511090.SH)
- **机器人ETF** (562500.SH)
- **芯片ETF** (588000.SH)
- **化工ETF** (516220.SH)
- **黄金ETF** (518800.SH)
- **恒生科技ETF** (513180.SH)

### 📊 可视化界面
- **Streamlit界面**: 现代化的Web界面
- **响应式设计**: 支持不同屏幕尺寸
- **实时反馈**: 回测过程实时显示进度

## 项目结构

```
taa_backtest_Agent/
├── agents/                 # 智能体模块
│   ├── __init__.py
│   └── trading_agent.py   # 交易回测智能体
├── config/                # 配置模块
│   ├── __init__.py
│   └── api_config.py      # API配置管理
├── output/                # 输出文件目录
├── reports/               # 报告文件目录
├── app.py                 # Streamlit主应用
├── backtradertest.py      # 原始回测脚本
├── requirements.txt       # 依赖包列表
├── .env                   # 环境变量配置
├── .gitignore            # Git忽略文件
└── README.md             # 项目说明
```

## 安装和使用

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd taa_backtest_Agent

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env` 文件并配置你的API密钥：

```bash
# 大模型API配置
DEEPSEEK_API_KEY=your_deepseek_api_key
TUSHARE_TOKEN=your_tushare_token
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
GOOGLE_API_KEY=your_google_api_key
QWEN_API_KEY=your_qwen_api_key

# 可选配置
OPENAI_BASE_URL=https://api.openai.com/v1
ANTHROPIC_BASE_URL=https://api.anthropic.com
GOOGLE_BASE_URL=https://generativelanguage.googleapis.com/v1beta
QWEN_BASE_URL=https://dashscope.aliyuncs.com/api/v1

# 应用配置
APP_NAME=量化交易回测系统
DEBUG=False

# 文件路径配置
OUTPUT_DIR=./output
REPORTS_DIR=./reports

# 默认回测参数
DEFAULT_INITIAL_CAPITAL=100000
DEFAULT_COMMISSION=0.001
DEFAULT_RISK_PERCENT=0.02
```

### 3. 运行应用

```bash
streamlit run app.py
```

应用将在浏览器中打开，默认地址为 `http://localhost:8501`

## 使用指南

### 1. 配置大模型API
- 在左侧边栏选择大模型提供商
- 输入对应的API密钥
- 系统会自动验证API密钥的有效性

### 2. 运行交易回测
- 在主界面选择"交易回测"
- 输入要回测的资产代码（每行一个）
- 设置回测时间范围
- 配置回测参数（初始资金、手续费率、风险比例）
- 点击"开始回测"按钮

### 3. 查看结果
- 查看回测汇总指标
- 下载详细的Excel报告
- 查看价格走势图表
- 阅读AI生成的分析报告

## 技术栈

- **前端**: Streamlit
- **回测引擎**: Backtrader
- **数据源**: Tushare
- **AI框架**: LangChain
- **数据处理**: Pandas, NumPy
- **可视化**: Matplotlib, Seaborn
- **配置管理**: Pydantic, python-dotenv

## 策略说明

### 买入策略

1. **趋势突破**: 价格突破阻力位且成交量放大
2. **缩量回调**: 价格回调至均线附近且成交量萎缩
3. **超卖反弹**: RSI或随机指标超卖后出现反弹信号
4. **均线多头**: 均线呈多头排列且MACD金叉

### 卖出策略

1. **高位滞涨**: 价格创新高但出现上影线且成交量放大
2. **支撑破位**: 价格跌破重要支撑位且成交量放大
3. **反弹无力**: 反弹过程中成交量萎缩且持续时间过长
4. **情绪过热**: RSI过度超买且连续上涨

## 风险提示

- 本系统仅用于学习和研究目的
- 历史回测结果不代表未来表现
- 实际交易请谨慎决策，注意风险控制
- 请确保API密钥的安全性

## 开发计划

- [ ] SAA战略资产配置回测
- [ ] TAA战术资产配置回测
- [ ] 更多技术指标支持
- [ ] 策略参数优化
- [ ] 实时交易接口
- [ ] 更多数据源支持

## 贡献

欢迎提交Issue和Pull Request来改进项目。

## 许可证

MIT License