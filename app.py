"""
量化交易回测系统 - Streamlit主界面
"""

import streamlit as st
import pandas as pd
import os
import json
from datetime import datetime, date
from config import config, LLMProvider, get_llm_config, validate_api_key
from config.etf_mapping import get_default_etf_display_string
from config.strategy_config import StrategyConfig, get_strategy_config, create_custom_config
from utils.multi_round_backtest import MultiRoundBacktestManager
from utils.report_generator import ComprehensiveReportGenerator
import re


# 页面配置
st.set_page_config(
    page_title="量化交易回测系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .agent-button {
        width: 100%;
        height: 60px;
        font-size: 1.1rem;
        font-weight: bold;
        margin: 10px 0;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """初始化会话状态"""
    if 'selected_llm' not in st.session_state:
        st.session_state.selected_llm = LLMProvider.DEEPSEEK
    if 'api_key' not in st.session_state:
        # 确保api_key是字符串类型
        api_key_value = config.deepseek_api_key
        st.session_state.api_key = str(api_key_value) if api_key_value is not None else ""
    if 'current_agent' not in st.session_state:
        st.session_state.current_agent = None
    if 'backtest_results' not in st.session_state:
        st.session_state.backtest_results = None
    if 'backtest_completed' not in st.session_state:
        st.session_state.backtest_completed = False
    if 'strategy_config' not in st.session_state:
        st.session_state.strategy_config = 'balanced'
    if 'multi_round_results' not in st.session_state:
        st.session_state.multi_round_results = None
    if 'multi_round_completed' not in st.session_state:
        st.session_state.multi_round_completed = False

def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">🤖 大模型配置</div>', unsafe_allow_html=True)
        
        # 大模型选择
        llm_options = [
            LLMProvider.DEEPSEEK,
            LLMProvider.OPENAI,
            LLMProvider.ANTHROPIC,
            LLMProvider.GOOGLE,
            LLMProvider.QWEN
        ]
        
        selected_llm = st.selectbox(
            "选择大模型提供商",
            llm_options,
            index=llm_options.index(st.session_state.selected_llm),
            key="llm_selector"
        )
        
        # 更新会话状态
        if selected_llm != st.session_state.selected_llm:
            st.session_state.selected_llm = selected_llm
            llm_config = get_llm_config(selected_llm)
            api_key_value = llm_config.get("api_key", "")
            # 确保api_key是字符串类型
            st.session_state.api_key = str(api_key_value) if api_key_value is not None else ""
        
        # API密钥输入
        api_key = st.text_input(
            "API密钥",
            value=st.session_state.api_key,
            type="password",
            help=f"请输入{selected_llm}的API密钥"
        )
        
        # 更新API密钥
        if api_key != st.session_state.api_key:
            # 确保api_key是字符串类型
            st.session_state.api_key = str(api_key) if api_key is not None else ""
        
        # 验证API密钥状态
        if api_key:
            st.markdown('<div class="status-success">✅ API密钥已配置</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-error">❌ 请配置API密钥</div>', unsafe_allow_html=True)

        # 数据源配置（放在LLM选择与API密钥下方）
        st.markdown('<div class="sidebar-header">📚 数据源配置</div>', unsafe_allow_html=True)
        try:
            from config.api_config import config as _api_cfg
        except Exception:
            _api_cfg = None

        _current_ds = st.session_state.get('data_source', 'akshare')
        _ds_label_default = 'AKShare' if _current_ds == 'akshare' else 'Tushare'
        data_source_label_sidebar = st.radio(
            "数据源",
            options=["AKShare", "Tushare"],
            index=(0 if _ds_label_default == 'AKShare' else 1),
            help="Tushare需要配置API Token；AKShare无需配置API",
            key="data_source_sidebar"
        )
        st.session_state['data_source'] = 'akshare' if data_source_label_sidebar == 'AKShare' else 'tushare'

        if st.session_state['data_source'] == 'tushare':
            _prefill_token = (_api_cfg.tushare_token if _api_cfg else os.environ.get('TUSHARE_TOKEN', ''))
            tushare_token_input = st.text_input(
                "Tushare Token",
                value=_prefill_token,
                type="password",
                help="选择Tushare时必须配置Token。可在此输入或在 .env 中设置 TUSHARE_TOKEN"
            )
            # 同步到运行时环境与配置
            if tushare_token_input != _prefill_token:
                os.environ['TUSHARE_TOKEN'] = tushare_token_input
                if _api_cfg is not None:
                    _api_cfg.tushare_token = tushare_token_input
            if not tushare_token_input:
                st.warning("已选择 Tushare，但尚未配置 Token。请在上方输入或在 .env 中配置 TUSHARE_TOKEN。")
            else:
                st.info("✅ Tushare Token 已配置")
        
        st.divider()
        
        # 智能体选择
        st.markdown('<div class="sidebar-header">🎯 回测模块选择</div>', unsafe_allow_html=True)
        
        # 交易回测按钮
        if st.button("🚀 交易回测", key="trading_btn", help="基础交易策略回测", use_container_width=True):
            st.session_state.current_agent = "Trading"
        
        # 再平衡回测按钮
        if st.button("⚖️ 再平衡回测", key="rebalance_btn", help="固定量化规则的TAA策略", use_container_width=True):
            st.session_state.current_agent = "Rebalance"
        
        # SAA回测按钮
        if st.button("📊 SAA回测", key="saa_btn", help="战略资产配置回测", use_container_width=True):
            st.session_state.current_agent = "SAA"
        
        # TAA回测按钮
        if st.button("📈 TAA回测", key="taa_btn", help="特定场景的量化回测", use_container_width=True):
            st.session_state.current_agent = "TAA"
        
        st.divider()
        
        # 系统信息
        st.markdown("### 📋 系统信息")
        st.info(f"""
        **应用名称**: {config.app_name}
        **版本**: {config.app_version}
        **当前模型**: {selected_llm}
        **输出目录**: {config.output_dir}
        """)

def render_main_content():
    """渲染主要内容区域"""
    # 根据当前智能体显示不同标题
    if st.session_state.current_agent == "Trading":
        st.markdown('<div class="main-header">🚀 金融街小电驴AI交易回测</div>', unsafe_allow_html=True)
    elif st.session_state.current_agent == "Rebalance":
        st.markdown('<div class="main-header">⚖️ 金融街小电驴AI再平衡回测</div>', unsafe_allow_html=True)
    elif st.session_state.current_agent == "SAA":
        st.markdown('<div class="main-header">📊 金融街小电驴AI SAA量化回测</div>', unsafe_allow_html=True)
    elif st.session_state.current_agent == "TAA":
        st.markdown('<div class="main-header">📈 金融街小电驴AI TAA量化回测</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="main-header">🚀 金融街小电驴AI量化回测系统</div>', unsafe_allow_html=True)
    
    # 根据选择的智能体显示不同内容
    if st.session_state.current_agent == "Trading":
        render_trading_agent()
    elif st.session_state.current_agent == "Rebalance":
        render_rebalance_agent()
    elif st.session_state.current_agent == "SAA":
        render_saa_agent()
    elif st.session_state.current_agent == "TAA":
        render_taa_agent()
    else:
        render_welcome_page()

def render_welcome_page():
    """渲染欢迎页面"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        ### 🚀 交易回测
        **基础交易策略回测**
        - 个股交易策略
        - 技术指标分析
        - 风险管理
        """)
    
    with col2:
        st.markdown("""
        ### ⚖️ 再平衡回测
        **固定量化规则TAA**
        - 固定再平衡规则
        - 量化配置策略
        - 自动化执行
        """)
    
    with col3:
        st.markdown("""
        ### 📊 SAA回测
        **战略资产配置回测**
        - 长期资产配置策略
        - 多资产类别分析
        - 风险收益优化
        """)
    
    with col4:
        st.markdown("""
        ### 📈 TAA回测
        **特定场景量化回测**
        - 特定市场场景
        - 动态策略调整
        - 情景分析
        """)
    
    st.markdown("---")
    st.markdown("### 🎯 快速开始")
    st.markdown("1. 在左侧选择大模型提供商并配置API密钥")
    st.markdown("2. 点击相应的智能体按钮开始回测")
    st.markdown("3. 根据提示输入回测参数")
    st.markdown("4. 查看回测结果和AI生成的分析报告")

def render_trading_agent():
    """渲染交易回测智能体界面"""
    st.markdown("## 🤖 交易回测智能体")
    
    # 创建选项卡
    tab1, tab2, tab3 = st.tabs(["📊 单轮回测", "🔄 多轮回测", "⚙️ 策略配置"])
    
    with tab1:
        render_single_backtest_tab()
    
    with tab2:
        render_multi_round_backtest_tab()
    
    with tab3:
        render_strategy_config_tab()

def render_single_backtest_tab():
    """渲染单轮回测选项卡"""
    st.subheader("📊 单轮回测")

    # 参数配置
    col1, col2 = st.columns(2)

    with col1:
        # 新增：基金/ETF输入保持不变
        assets = st.text_area(
            "基金/ETF 代码 (每行一个)",
            value=get_default_etf_display_string(),
            help="输入ETF代码，每行一个。格式：名称 (代码)。默认包含：可转债ETF、军工ETF、沪深300ETF、信用债ETF、30年国债ETF、机器人ETF、芯片ETF、化工ETF、黄金ETF、恒生科技ETF"
        )

        # 股票窗口与基金窗口类似：每行一个，支持“名称 (代码)”
        hk_input = st.text_area(
            "港股股票 (每行一个)",
            value="阿里巴巴 (09988.HK)\n中国移动 (00941.HK)",
            help="输入港股，每行一个。支持名称或代码；推荐使用“名称 (代码)”格式"
        )
        a_input = st.text_area(
            "A股股票 (每行一个)",
            value="宁德时代 (300750.SZ)\n贵州茅台 (600519.SH)",
            help="输入A股，每行一个。支持名称或代码；推荐使用“名称 (代码)”格式"
        )
    
    with col2:
        initial_capital = st.number_input(
            "初始资金",
            min_value=10000,
            value=100000,
            step=10000
        )
        
        commission = st.number_input(
            "手续费率",
            min_value=0.0,
            max_value=0.01,
            value=0.001,
            step=0.0001,
            format="%.4f"
        )
        
        risk_percent = st.number_input(
            "单笔风险比例",
            min_value=0.01,
            max_value=0.1,
            value=0.02,
            step=0.01,
            format="%.2f"
        )

        # 无风险年化收益率设置（用于夏普比率计算，按周期折算）
        rf_annual_pct = st.number_input(
            "无风险年化收益率(%)",
            min_value=0.0,
            max_value=20.0,
            value=1.5,
            step=0.1,
            help="用于夏普比率计算；将按数据周期折算",
            key="rf_annual_pct_single"
        )
        
        # 日期配置移至右侧
        start_date = st.date_input(
            "开始日期",
            value=date(2022, 1, 1)
        )
        
        end_date = st.date_input(
            "结束日期", 
            value=date.today()
        )

        # 策略配置选择
        strategy_options = ['conservative', 'balanced', 'aggressive', 'custom']
        strategy_config = st.selectbox(
            "策略配置",
            strategy_options,
            index=strategy_options.index(st.session_state.strategy_config) if st.session_state.strategy_config in strategy_options else 1,
            help="选择预设策略配置或自定义配置"
        )
        st.session_state.strategy_config = strategy_config
    
    # 运行回测按钮
    if st.button("🚀 开始回测", type="primary"):
        if not st.session_state.get('selected_llm') or not st.session_state.get('api_key'):
            st.error("请先在左侧配置大模型API")
            return
        
        # 名称到代码映射
        name_code_map = {
            '阿里巴巴': '09988.HK',
            '中国移动': '00941.HK',
            '宁德时代': '300750.SZ',
            '贵州茅台': '600519.SH',
            'CATL': '300750.SZ',
            'Kweichow Moutai': '600519.SH'
        }

        # 处理资产代码，支持"名称 (代码)"格式与直接名称/代码
        def extract_asset_code(asset_line):
            asset_line = asset_line.strip()
            if not asset_line:
                return None
            
            # 检查是否是"名称 (代码)"格式
            match = re.search(r'\(([^)]+)\)$', asset_line)
            if match:
                return match.group(1)  # 返回括号内的代码
            else:
                # 若为常见名称，映射到代码；否则直接返回原始输入
                return name_code_map.get(asset_line, asset_line)
        
        # ETF列表
        asset_list = [extract_asset_code(asset) for asset in assets.split('\n')]
        asset_list = [asset for asset in asset_list if asset]  # 过滤掉None值

        # 港股与A股列表（每行一个）
        def parse_line_assets(s: str):
            items = [i.strip() for i in s.split('\n') if i.strip()]
            return [extract_asset_code(i) for i in items]
        hk_list = parse_line_assets(hk_input)
        a_list = parse_line_assets(a_input)

        asset_list = asset_list + hk_list + a_list
        
        if not asset_list:
            st.error("请输入至少一个资产代码")
            return
        
        with st.spinner("正在运行回测..."):
            # 导入交易回测智能体
            from agents import TradingBacktestAgent
            
            # 创建智能体实例
            agent = TradingBacktestAgent(
                llm_provider=st.session_state.selected_llm,
                api_key=st.session_state.api_key,
                data_source=st.session_state.get('data_source', 'akshare')
            )
            
            # 运行回测
            try:
                backtest_results = agent.run_backtest(
                    assets=asset_list,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d'),
                    initial_capital=initial_capital,
                    commission=commission,
                    risk_percent=risk_percent,
                    strategy_config=strategy_config,
                    risk_free_annual_rate=rf_annual_pct/100.0
                )
                
                # 保存结果到session state
                st.session_state.backtest_results = backtest_results
                st.session_state.backtest_completed = True
                # 保存回测元信息用于报告头部展示
                try:
                    st.session_state.backtest_meta = {
                        "start_date": start_date.strftime('%Y-%m-%d'),
                        "end_date": end_date.strftime('%Y-%m-%d'),
                        "run_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                except Exception:
                    pass
                
                # 显示结果
                st.success("回测完成！")
            except ValueError as e:
                if "API密钥" in str(e):
                    st.error("❌ API密钥配置错误")
                    st.warning("请在左侧边栏配置有效的API密钥后再运行回测")
                    st.info("💡 提示：确保API密钥不为空且格式正确")
                else:
                    st.error(f"参数错误: {str(e)}")
            except Exception as e:
                st.error(f"回测过程中发生错误: {str(e)}")
                st.exception(e)
    
    # 显示保存的回测结果
    if st.session_state.backtest_completed and st.session_state.backtest_results:
        backtest_results = st.session_state.backtest_results
        
        st.divider()
        st.subheader("📊 回测结果")
        
        # 显示汇总结果
        if backtest_results.get('summary'):
            summary = backtest_results['summary']
            
            # 若使用了模拟数据，显著提示
            if summary.get('used_simulated_data'):
                st.warning("⚠️ 数据获取失败，使用了模拟数据进行回测，结果仅供参考。")

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("初始资金", f"¥{summary['initial_capital']:,.0f}")
            with col2:
                st.metric("最终资金", f"¥{summary['final_capital']:,.0f}")
            with col3:
                st.metric("总收益", f"¥{summary['total_return']:,.0f}")
            with col4:
                st.metric("收益率", f"{summary['return_rate']:.2f}%")
            st.caption(f"数据源：{'AKShare' if summary.get('data_source')=='akshare' else 'Tushare'}")
        
        # 显示详细结果
        st.subheader("📊 详细回测结果")
        
        results_data = []
        for result in backtest_results['results']:
            if 'error' not in result:
                results_data.append({
                    "资产代码": result['symbol'],
                    "收益率(%)": f"{result['return_rate']:.2f}%",
                    "夏普比率": f"{result['sharpe_ratio']:.2f}",
                    "最大回撤(%)": f"{result['max_drawdown']:.2f}%",
                    "交易次数": result['total_trades'],
                    "胜率(%)": f"{result['winning_trades']/(result['total_trades'] or 1)*100:.1f}%"
                })
            else:
                results_data.append({
                    "资产代码": result.get('symbol', '未知'),
                    "错误信息": result['error'],
                    "收益率(%)": "N/A",
                    "夏普比率": "N/A",
                    "最大回撤(%)": "N/A",
                    "交易次数": "N/A",
                    "胜率(%)": "N/A"
                })
        
        results_df = pd.DataFrame(results_data)
        st.dataframe(results_df, use_container_width=True)
        
        # 显示图表
        if backtest_results.get('charts'):
            st.subheader("📈 回测图表")
            shown_count = 0
            for chart_path in backtest_results['charts']:
                if os.path.exists(chart_path):
                    st.image(chart_path, caption=f"回测图表: {os.path.basename(chart_path)}")
                    try:
                        with open(chart_path, 'rb') as f:
                            img_bytes = f.read()
                        st.download_button(
                            label="📥 下载图表",
                            data=img_bytes,
                            file_name=os.path.basename(chart_path),
                            mime="image/png"
                        )
                    except Exception:
                        pass
                    shown_count += 1
            if shown_count == 0:
                st.info("未生成图表，请检查数据源与参数设置。")
        
        # 显示Excel报告下载
        if backtest_results.get('excel_reports'):
            st.subheader("📋 Excel报告")
            for excel_path in backtest_results['excel_reports']:
                if os.path.exists(excel_path):
                    with open(excel_path, 'rb') as f:
                        excel_data = f.read()
                    
                    st.download_button(
                        label="📥 下载Excel报告",
                        data=excel_data,
                        file_name=os.path.basename(excel_path),
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
        else:
            st.info("未生成Excel报告，请检查数据源与参数设置。")
        
        # 显示AI分析报告
        if backtest_results.get('ai_report'):
            st.subheader("🤖 AI分析报告")
            # 组合真实报告日期与回测期间作为头部信息，避免模型生成“（假设）”日期
            try:
                meta = st.session_state.get('backtest_meta', {}) or {}
                report_date = meta.get('run_time') or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                period_start = meta.get('start_date') or '-'
                period_end = meta.get('end_date') or '-'
                src = backtest_results.get('summary', {}).get('data_source')
                header = f"报告日期：{report_date}\n回测期间：{period_start} 至 {period_end}"
                if src:
                    header += f"\n数据源：{src}"
                ai_text = header + "\n\n" + backtest_results['ai_report']
            except Exception:
                ai_text = backtest_results['ai_report']
            
            # 显示报告内容
            st.text_area(
                "分析报告",
                value=ai_text,
                height=400,
                disabled=True
            )
            
            # 添加Markdown导出按钮
            col1, col2 = st.columns([1, 4])
            with col1:
                st.download_button(
                    label="📄 导出Markdown",
                    data=ai_text,
                    file_name=f"AI分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )
        
        # 添加清除结果按钮
        if st.button("🗑️ 清除结果", help="清除当前回测结果"):
            st.session_state.backtest_results = None
            st.session_state.backtest_completed = False
            st.rerun()



def render_saa_agent():
    """渲染SAA回测智能体界面"""
    st.markdown("## 📊 SAA战略资产配置回测")
    st.info("SAA回测功能正在开发中，敬请期待...")

def render_multi_round_backtest_tab():
    """渲染多轮回测选项卡"""
    st.subheader("🔄 多轮回测")
    
    col1, col2 = st.columns(2)
    
    with col1:
        assets = st.text_area(
            "基金/ETF 代码 (每行一个)",
            value=get_default_etf_display_string(),
            help="输入ETF代码，每行一个"
        )

        # 股票窗口与基金窗口类似：每行一个，支持“名称 (代码)”
        hk_input = st.text_area(
            "港股股票 (每行一个)",
            value="阿里巴巴 (09988.HK)\n中国移动 (00941.HK)"
        )
        a_input = st.text_area(
            "A股股票 (每行一个)",
            value="宁德时代 (300750.SZ)\n贵州茅台 (600519.SH)"
        )
        
        rounds = st.number_input(
            "回测轮次",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            help="多轮回测的总轮次"
        )
    
    with col2:
        # 日期配置移至右侧
        start_date = st.date_input(
            "开始日期",
            value=date(2022, 1, 1),
            key="multi_start_date"
        )
        
        end_date = st.date_input(
            "结束日期", 
            value=date.today(),
            key="multi_end_date"
        )

        initial_capital = st.number_input(
            "初始资金",
            min_value=10000,
            value=100000,
            step=10000,
            key="multi_initial_capital"
        )
        
        # 参数范围配置
        st.markdown("**参数搜索范围**")
        
        commission_range = st.slider(
            "手续费率范围",
            min_value=0.0001,
            max_value=0.01,
            value=(0.0005, 0.002),
            step=0.0001,
            format="%.4f"
        )
        
        risk_range = st.slider(
            "风险比例范围",
            min_value=0.01,
            max_value=0.1,
            value=(0.01, 0.05),
            step=0.01,
            format="%.2f"
        )
        
        threshold_range = st.slider(
            "买卖阈值范围",
            min_value=0.1,
            max_value=1.0,
            value=(0.3, 0.8),
            step=0.1,
            format="%.1f"
        )

        # 无风险年化收益率（用于夏普比率计算，按周期折算）
        rf_annual_pct_multi = st.number_input(
            "无风险年化收益率(%)",
            min_value=0.0,
            max_value=20.0,
            value=1.5,
            step=0.1,
            help="用于夏普比率计算；将按数据周期折算",
            key="rf_annual_pct_multi"
        )
    
    # 运行多轮回测按钮
    if st.button("🚀 开始多轮回测", type="primary", key="multi_backtest_btn"):
        if not st.session_state.get('selected_llm') or not st.session_state.get('api_key'):
            st.error("请先在左侧配置大模型API")
            return
        
        # 名称到代码映射
        name_code_map = {
            '阿里巴巴': '09988.HK',
            '中国移动': '00941.HK',
            '宁德时代': '300750.SZ',
            '贵州茅台': '600519.SH',
            'CATL': '300750.SZ',
            'Kweichow Moutai': '600519.SH'
        }

        # 处理资产代码
        def extract_asset_code(asset_line):
            asset_line = asset_line.strip()
            if not asset_line:
                return None
            
            match = re.search(r'\(([^)]+)\)$', asset_line)
            if match:
                return match.group(1)
            else:
                return name_code_map.get(asset_line, asset_line)
        
        asset_list = [extract_asset_code(asset) for asset in assets.split('\n')]
        asset_list = [asset for asset in asset_list if asset]
        # 港股与A股
        def parse_comma_assets(s: str):
            items = [i.strip() for i in s.split(',') if i.strip()]
            return [extract_asset_code(i) for i in items]
        asset_list += parse_comma_assets(hk_input)
        asset_list += parse_comma_assets(a_input)
        
        if not asset_list:
            st.error("请输入至少一个资产代码")
            return
        
        # 显示终端输出提示
        st.info("🔍 **实时进度监控**: 请查看终端窗口以获取详细的回测进度信息")
        
        # 创建一个占位符用于显示状态
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        try:
            status_placeholder.info("🚀 正在初始化多轮回测...")
            
            # 创建交易代理
            from agents.trading_agent import TradingBacktestAgent
            agent = TradingBacktestAgent(
                llm_provider=st.session_state.selected_llm,
                api_key=st.session_state.api_key,
                data_source=st.session_state.get('data_source', 'akshare')
            )
            
            # 创建多轮回测管理器
            manager = MultiRoundBacktestManager(agent=agent)
            
            # 定义参数网格（扩大分散度，包含组合模式）
            custom_params = {
                'commission': [commission_range[0], commission_range[1]],
                'risk_percent': [risk_range[0], risk_range[1]],
                'buy_threshold': [threshold_range[0], threshold_range[1]],
                'sell_threshold': [threshold_range[0], threshold_range[1]],
                'combination_mode': ['any', 'majority', 'weighted_vote']
            }
            
            status_placeholder.info("📊 正在运行多轮回测... (详细进度请查看终端与下方进度)")
            progress_bar.progress(0.1)
            # 在UI中展示实时进度与轮次摘要
            logs_placeholder = st.empty()

            def ui_progress_callback(update: dict):
                try:
                    total = update.get('total') or 1
                    completed = update.get('completed', 0)
                    pct = max(0.0, min(1.0, completed / total))
                    progress_bar.progress(pct)

                    rid = update.get('round_id')
                    status = update.get('status', '')
                    summary = update.get('summary', {}) or {}
                    if rid:
                        rr = summary.get('return_rate')
                        sr = summary.get('sharpe_ratio')
                        tt = summary.get('total_trades')
                        line = f"第 {rid} 轮 {status} - 收益率: {rr:.2f}%" if rr is not None else f"第 {rid} 轮 {status} - 收益率: -"
                        line += f"; 夏普: {sr:.2f}" if sr is not None else "; 夏普: -"
                        line += f"; 交易数: {tt}" if tt is not None else "; 交易数: -"
                    else:
                        line = "🎉 多轮回测完成"

                    st.session_state.setdefault('multi_round_logs', [])
                    st.session_state.multi_round_logs.append(line)
                    # 仅显示最近20条，避免UI过长
                    logs_placeholder.text("\n".join(st.session_state.multi_round_logs[-20:]))
                except Exception:
                    pass
            
            # 运行多轮回测
            results = manager.run_multi_round_backtest(
                assets=asset_list,
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d'),
                initial_capital=initial_capital,
                base_config='balanced',
                custom_params=custom_params,
                max_workers=2,
                max_rounds=rounds,
                progress_callback=ui_progress_callback,
                risk_free_annual_rate=rf_annual_pct_multi/100.0
            )
            
            progress_bar.progress(0.7)
            
            status_placeholder.info("📊 正在分析回测结果...")
            # 分析结果
            analysis = manager.analyze_results()
            progress_bar.progress(0.8)
            
            status_placeholder.info("📝 正在生成综合报告并保存详细结果...")
            # 生成综合报告
            report_generator = ComprehensiveReportGenerator()
            report_paths = report_generator.generate_comprehensive_report(results, analysis)
            progress_bar.progress(0.9)

            # 保存详细Excel/JSON以及带策略描述的HTML报告
            try:
                import os
                import time
                os.makedirs('reports', exist_ok=True)
                run_tag = time.strftime('%Y%m%d_%H%M%S', time.localtime())
                output_path = os.path.join('reports', f"multi_round_{run_tag}")
                manager.save_results(output_path)
            except Exception as _e:
                st.warning(f"保存详细结果时出现问题: {_e}")
            
            # 保存结果到session state
            # 若任何轮次使用模拟数据，在显著位置提示
            try:
                any_mock = any([r.get('used_simulated_data') for r in results if isinstance(r, dict)])
                if any_mock:
                    st.warning("⚠️ 部分轮次数据获取失败，使用了模拟数据进行回测，结果仅供参考。")
            except Exception:
                pass

            st.session_state.multi_round_results = {
                'results': results,
                'analysis': analysis,
                'report_paths': report_paths
            }
            st.session_state.multi_round_completed = True
            
            progress_bar.progress(1.0)
            status_placeholder.success("🎉 多轮回测完成！")
            st.success("多轮回测完成！请查看下方结果或终端输出获取详细信息。")
            
        except Exception as e:
            status_placeholder.error(f"❌ 多轮回测过程中发生错误: {str(e)}")
            st.error(f"多轮回测过程中发生错误: {str(e)}")
            st.exception(e)
    
    # 显示多轮回测结果
    if st.session_state.multi_round_completed and st.session_state.multi_round_results:
        render_multi_round_results()

def render_multi_round_results():
    """渲染多轮回测结果"""
    results_data = st.session_state.multi_round_results
    analysis = results_data['analysis']
    report_paths = results_data['report_paths']
    
    st.divider()
    st.subheader("📊 多轮回测结果")
    
    # 检查analysis对象是否包含错误信息
    if 'error' in analysis:
        st.error(f"分析过程中出现错误: {analysis['error']}")
        return
    
    # 检查analysis对象是否包含必要的统计信息
    if 'return_rate_stats' not in analysis:
        st.warning("暂无有效的回测结果数据")
        return
    
    # 显示汇总统计
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总轮次", analysis.get('total_rounds', 0))
    with col2:
        st.metric("有效轮次", analysis.get('valid_rounds', 0))
    with col3:
        st.metric("平均收益率", f"{analysis['return_rate_stats']['mean']:.2f}%")
    with col4:
        st.metric("最高收益率", f"{analysis['return_rate_stats']['max']:.2f}%")
    
    # 显示最佳策略
    st.subheader("🏆 最佳策略配置")
    
    if 'best_return_result' in analysis and 'best_sharpe_result' in analysis:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**最高收益率配置**")
            best_return = analysis['best_return_result']
            st.json({
                "轮次": best_return['round_id'],
                "收益率": f"{best_return['return_rate']:.2f}%",
                "夏普比率": f"{best_return['sharpe_ratio']:.3f}",
                "最大回撤": f"{best_return['max_drawdown']:.2f}%"
            })
        
        with col2:
            st.markdown("**最高夏普比率配置**")
            best_sharpe = analysis['best_sharpe_result']
            st.json({
                "轮次": best_sharpe['round_id'],
                "收益率": f"{best_sharpe['return_rate']:.2f}%",
                "夏普比率": f"{best_sharpe['sharpe_ratio']:.3f}",
                "最大回撤": f"{best_sharpe['max_drawdown']:.2f}%"
            })
    else:
        st.info("暂无最佳策略配置数据")

    # 策略详情表（完整描述）
    st.subheader("🧭 策略详情表")
    try:
        import pandas as pd
        results_list = results_data.get('results', [])
        # 扁平化每轮的基础参数与策略参数，便于查看完整策略描述
        def _flatten_strategy_row(r: dict) -> dict:
            base = r.get('parameters', {}).get('base_params', {})
            strat = r.get('parameters', {}).get('strategy_params', {})
            row = {
                'round_id': r.get('round_id'),
                'return_rate': r.get('return_rate'),
                'total_trades': r.get('total_trades'),
                'combination_mode': base.get('combination_mode'),
                'risk_percent': base.get('risk_percent'),
                'buy_threshold': base.get('buy_threshold'),
                'sell_threshold': base.get('sell_threshold'),
            }
            for sname, sparams in strat.items():
                for k, v in sparams.items():
                    row[f'{sname}.{k}'] = v
            return row

        flattened_rows = [_flatten_strategy_row(r) for r in results_list if 'error' not in r]
        if flattened_rows:
            df = pd.DataFrame(flattened_rows)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("暂无策略详情数据或所有轮次失败")
    except Exception as _e:
        st.warning(f"显示策略详情表时出现问题: {_e}")

    # 显示图表
    st.subheader("📈 分析图表")
    chart_files = ['return_distribution.png', 'return_vs_sharpe.png', 'drawdown_distribution.png', 'parameter_analysis.png']
    
    for chart_file in chart_files:
        chart_path = os.path.join("reports", chart_file)
        if os.path.exists(chart_path):
            st.image(chart_path, caption=chart_file.replace('.png', '').replace('_', ' ').title())
    
    # 下载报告
    st.subheader("📋 下载报告")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'html_report' in report_paths and os.path.exists(report_paths['html_report']):
            with open(report_paths['html_report'], 'r', encoding='utf-8') as f:
                html_data = f.read()
            st.download_button(
                label="📄 下载HTML报告",
                data=html_data,
                file_name="comprehensive_report.html",
                mime="text/html"
            )
    
    with col2:
        if 'summary_excel' in report_paths and os.path.exists(report_paths['summary_excel']):
            with open(report_paths['summary_excel'], 'rb') as f:
                excel_data = f.read()
            st.download_button(
                label="📊 下载Excel汇总",
                data=excel_data,
                file_name="summary_table.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    
    with col3:
        if 'analysis_json' in report_paths and os.path.exists(report_paths['analysis_json']):
            with open(report_paths['analysis_json'], 'r', encoding='utf-8') as f:
                json_data = f.read()
            st.download_button(
                label="📋 下载分析JSON",
                data=json_data,
                file_name="analysis_results.json",
                mime="application/json"
            )
    
    # 清除结果按钮
    if st.button("🗑️ 清除多轮回测结果", help="清除当前多轮回测结果"):
        st.session_state.multi_round_results = None
        st.session_state.multi_round_completed = False
        st.rerun()

def render_strategy_config_tab():
    """渲染策略配置选项卡"""
    st.subheader("⚙️ 策略配置")
    
    # 预设配置选择
    config_options = ['conservative', 'balanced', 'aggressive']
    selected_config = st.selectbox(
        "选择预设配置",
        config_options,
        index=1,
        help="选择预设的策略配置"
    )
    
    # 显示当前配置
    config = get_strategy_config(selected_config)
    
    st.markdown("### 📋 当前配置详情")
    
    # 基础参数
    st.markdown("**基础参数**")
    st.json({
        "风险比例": config.risk_percent,
        "买入阈值": config.buy_threshold,
        "卖出阈值": config.sell_threshold,
        "组合模式": config.combination_mode
    })
    
    # 买入策略
    st.markdown("**买入策略配置**")
    buy_strategies_data = {}
    for strategy_name, strategy_config in config.buy_strategies.items():
        buy_strategies_data[strategy_name] = {
            "启用": strategy_config['enabled'],
            "权重": strategy_config['weight'],
            "参数": strategy_config['params']
        }
    st.json(buy_strategies_data)
    
    # 卖出策略
    st.markdown("**卖出策略配置**")
    sell_strategies_data = {}
    for strategy_name, strategy_config in config.sell_strategies.items():
        sell_strategies_data[strategy_name] = {
            "启用": strategy_config['enabled'],
            "权重": strategy_config['weight'],
            "参数": strategy_config['params']
        }
    st.json(sell_strategies_data)
    
    # 自定义配置编辑器
    st.markdown("### ✏️ 自定义配置")
    
    with st.expander("编辑自定义配置"):
        st.markdown("**基础参数设置**")
        
        col1, col2 = st.columns(2)
        with col1:
            custom_risk = st.slider("风险比例", 0.01, 0.1, config.risk_percent, 0.01)
            custom_buy_threshold = st.slider("买入阈值", 0.1, 1.0, config.buy_threshold, 0.1)
        
        with col2:
            custom_sell_threshold = st.slider("卖出阈值", 0.1, 1.0, config.sell_threshold, 0.1)
        
        custom_combination_mode = st.selectbox(
            "组合模式",
            ['any', 'all', 'majority', 'weighted_vote'],
            index=['any', 'all', 'majority', 'weighted_vote'].index(config.combination_mode)
        )
        
        if st.button("💾 保存自定义配置"):
            # 创建自定义配置
            custom_config = create_custom_config(
                risk_percent=custom_risk,
                buy_threshold=custom_buy_threshold,
                sell_threshold=custom_sell_threshold,
                combination_mode=custom_combination_mode
            )
            
            # 保存到session state
            st.session_state.strategy_config = 'custom'
            st.session_state.custom_strategy_config = custom_config
            
            st.success("自定义配置已保存！")

def render_rebalance_agent():
    """渲染再平衡回测智能体界面"""
    st.markdown("## ⚖️ 再平衡回测 - 固定量化规则TAA")
    
    # 创建选项卡
    tab1, tab2 = st.tabs(["📊 策略配置", "📈 回测结果"])
    
    with tab1:
        st.subheader("再平衡策略配置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 基础配置")
            
            # 再平衡频率
            rebalance_freq = st.selectbox(
                "再平衡频率",
                ["月度", "季度", "半年度", "年度"],
                index=1,
                help="选择资产组合再平衡的频率"
            )
            
            # 目标权重配置
            st.markdown("### 🎯 目标权重配置")
            
            # 股票权重
            equity_weight = st.slider(
                "股票权重 (%)",
                min_value=0,
                max_value=100,
                value=60,
                step=5,
                help="股票类资产的目标权重"
            )
            
            # 债券权重
            bond_weight = st.slider(
                "债券权重 (%)",
                min_value=0,
                max_value=100,
                value=30,
                step=5,
                help="债券类资产的目标权重"
            )
            
            # 商品权重
            commodity_weight = st.slider(
                "商品权重 (%)",
                min_value=0,
                max_value=100,
                value=10,
                step=5,
                help="商品类资产的目标权重"
            )
            
            # 权重验证
            total_weight = equity_weight + bond_weight + commodity_weight
            if total_weight != 100:
                st.error(f"权重总和为 {total_weight}%，请调整至100%")
            else:
                st.success("✅ 权重配置正确")
        
        with col2:
            st.markdown("### 📊 资产选择")
            
            # 股票ETF选择
            equity_etfs = st.multiselect(
                "股票ETF",
                ["510300.SH", "510500.SH", "159915.SZ", "512100.SH"],
                default=["510300.SH", "510500.SH"],
                help="选择股票类ETF"
            )
            
            # 债券ETF选择
            bond_etfs = st.multiselect(
                "债券ETF",
                ["511010.SH", "511260.SH", "159926.SZ"],
                default=["511010.SH"],
                help="选择债券类ETF"
            )
            
            # 商品ETF选择
            commodity_etfs = st.multiselect(
                "商品ETF",
                ["518880.SH", "159980.SZ", "159934.SZ"],
                default=["518880.SH"],
                help="选择商品类ETF"
            )
            
            st.markdown("### ⚙️ 再平衡规则")
            
            # 偏离阈值
            deviation_threshold = st.slider(
                "偏离阈值 (%)",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
                help="当实际权重偏离目标权重超过此阈值时触发再平衡"
            )
            
            # 最小调整金额
            min_adjustment = st.number_input(
                "最小调整金额 (元)",
                min_value=100,
                max_value=10000,
                value=1000,
                step=100,
                help="低于此金额的调整将被忽略"
            )
            
            # 回测时间范围
            st.markdown("### 📅 回测时间")
            
            start_date = st.date_input(
                "开始日期",
                value=datetime(2020, 1, 1),
                key="rebalance_start_date"
            )
            
            end_date = st.date_input(
                "结束日期",
                value=datetime.now().date(),
                key="rebalance_end_date"
            )
        
        # 开始回测按钮
        if st.button("🚀 开始再平衡回测", type="primary", disabled=(total_weight != 100)):
            if not equity_etfs and not bond_etfs and not commodity_etfs:
                st.error("请至少选择一个ETF")
            else:
                with st.spinner("正在执行再平衡回测..."):
                    # 这里将来会调用实际的再平衡回测逻辑
                    st.session_state.rebalance_results = {
                        "config": {
                            "frequency": rebalance_freq,
                            "weights": {
                                "equity": equity_weight,
                                "bond": bond_weight,
                                "commodity": commodity_weight
                            },
                            "assets": {
                                "equity": equity_etfs,
                                "bond": bond_etfs,
                                "commodity": commodity_etfs
                            },
                            "deviation_threshold": deviation_threshold,
                            "min_adjustment": min_adjustment,
                            "start_date": start_date,
                            "end_date": end_date
                        },
                        "status": "completed"
                    }
                    st.success("✅ 再平衡回测完成！请查看结果选项卡。")
    
    with tab2:
        if hasattr(st.session_state, 'rebalance_results') and st.session_state.rebalance_results:
            st.subheader("📈 再平衡回测结果")
            
            # 显示配置信息
            config = st.session_state.rebalance_results["config"]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("再平衡频率", config["frequency"])
                st.metric("偏离阈值", f"{config['deviation_threshold']}%")
            
            with col2:
                st.metric("股票权重", f"{config['weights']['equity']}%")
                st.metric("债券权重", f"{config['weights']['bond']}%")
            
            with col3:
                st.metric("商品权重", f"{config['weights']['commodity']}%")
                st.metric("最小调整金额", f"{config['min_adjustment']}元")
            
            st.markdown("---")
            
            # 模拟结果展示
            st.markdown("### 📊 回测结果概览")
            st.info("🚧 详细的回测结果分析功能正在开发中...")
            
            # 清除结果按钮
            if st.button("🗑️ 清除结果", key="clear_rebalance_results"):
                del st.session_state.rebalance_results
                st.rerun()
        else:
            st.info("请先在策略配置选项卡中配置并运行再平衡回测")

def render_taa_agent():
    """渲染TAA回测智能体界面"""
    st.markdown("## 📈 TAA特定场景量化回测")
    
    # 创建选项卡
    tab1, tab2 = st.tabs(["🎯 场景配置", "📊 回测分析"])
    
    with tab1:
        st.subheader("特定场景配置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 市场场景选择")
            
            scenario_type = st.selectbox(
                "场景类型",
                ["牛市场景", "熊市场景", "震荡市场景", "危机场景", "复苏场景"],
                help="选择要分析的特定市场场景"
            )
            
            # 场景参数配置
            if scenario_type == "牛市场景":
                st.markdown("**牛市场景参数**")
                bull_threshold = st.slider("牛市判断阈值 (%)", 5, 30, 15)
                bull_duration = st.slider("持续时间 (月)", 3, 24, 6)
                
            elif scenario_type == "熊市场景":
                st.markdown("**熊市场景参数**")
                bear_threshold = st.slider("熊市判断阈值 (%)", -30, -5, -15)
                bear_duration = st.slider("持续时间 (月)", 3, 24, 6)
                
            elif scenario_type == "震荡市场景":
                st.markdown("**震荡市场景参数**")
                volatility_threshold = st.slider("波动率阈值 (%)", 10, 50, 25)
                sideways_duration = st.slider("持续时间 (月)", 6, 36, 12)
            
            # 策略选择
            st.markdown("### 🎯 策略选择")
            strategy_approach = st.selectbox(
                "策略方法",
                ["动量策略", "均值回归", "风险平价", "动态对冲"],
                help="选择在特定场景下使用的策略方法"
            )
        
        with col2:
            st.markdown("### 📊 资产配置")
            
            # 资产类别权重
            st.markdown("**动态权重配置**")
            
            if scenario_type in ["牛市场景", "复苏场景"]:
                default_equity = 70
                default_bond = 20
                default_commodity = 10
            elif scenario_type == "熊市场景":
                default_equity = 30
                default_bond = 60
                default_commodity = 10
            else:  # 震荡市场景、危机场景
                default_equity = 50
                default_bond = 40
                default_commodity = 10
            
            scenario_equity = st.slider(
                f"{scenario_type} - 股票权重 (%)",
                0, 100, default_equity, 5
            )
            scenario_bond = st.slider(
                f"{scenario_type} - 债券权重 (%)",
                0, 100, default_bond, 5
            )
            scenario_commodity = st.slider(
                f"{scenario_type} - 商品权重 (%)",
                0, 100, default_commodity, 5
            )
            
            total_scenario_weight = scenario_equity + scenario_bond + scenario_commodity
            if total_scenario_weight != 100:
                st.error(f"权重总和为 {total_scenario_weight}%，请调整至100%")
            else:
                st.success("✅ 权重配置正确")
            
            # 回测参数
            st.markdown("### ⚙️ 回测参数")
            
            scenario_start_date = st.date_input(
                "回测开始日期",
                value=datetime(2018, 1, 1),
                key="scenario_start_date"
            )
            
            scenario_end_date = st.date_input(
                "回测结束日期",
                value=datetime.now().date(),
                key="scenario_end_date"
            )
            
            rebalance_trigger = st.selectbox(
                "再平衡触发条件",
                ["场景变化时", "定期再平衡", "偏离阈值触发"],
                help="选择何时触发资产再平衡"
            )
        
        # 开始场景回测
        if st.button("🎯 开始场景回测", type="primary", disabled=(total_scenario_weight != 100)):
            with st.spinner(f"正在执行{scenario_type}回测分析..."):
                # 这里将来会调用实际的场景回测逻辑
                st.session_state.scenario_results = {
                    "scenario_type": scenario_type,
                    "strategy": strategy_approach,
                    "weights": {
                        "equity": scenario_equity,
                        "bond": scenario_bond,
                        "commodity": scenario_commodity
                    },
                    "dates": {
                        "start": scenario_start_date,
                        "end": scenario_end_date
                    },
                    "status": "completed"
                }
                st.success(f"✅ {scenario_type}回测完成！请查看回测分析选项卡。")
    
    with tab2:
        if hasattr(st.session_state, 'scenario_results') and st.session_state.scenario_results:
            st.subheader("📊 场景回测分析")
            
            results = st.session_state.scenario_results
            
            # 显示场景信息
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("场景类型", results["scenario_type"])
                st.metric("策略方法", results["strategy"])
            
            with col2:
                st.metric("股票权重", f"{results['weights']['equity']}%")
                st.metric("债券权重", f"{results['weights']['bond']}%")
            
            with col3:
                st.metric("商品权重", f"{results['weights']['commodity']}%")
                st.metric("回测天数", f"{(results['dates']['end'] - results['dates']['start']).days}天")
            
            st.markdown("---")
            
            # 场景分析结果
            st.markdown("### 📈 场景分析结果")
            st.info("🚧 详细的场景分析和回测结果功能正在开发中...")
            
            # 清除结果按钮
            if st.button("🗑️ 清除结果", key="clear_scenario_results"):
                del st.session_state.scenario_results
                st.rerun()
        else:
            st.info("请先在场景配置选项卡中配置并运行场景回测")

def main():
    """主函数"""
    initialize_session_state()
    render_sidebar()
    render_main_content()

if __name__ == "__main__":
    main()