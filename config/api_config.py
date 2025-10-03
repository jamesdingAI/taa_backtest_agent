"""
API配置管理模块
管理各种API的配置信息和连接设置
"""

import os
from typing import Dict, Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class APIConfig(BaseSettings):
    """API配置类"""
    
    # DeepSeek配置
    deepseek_api_key: str = Field(default="", env="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", env="DEEPSEEK_BASE_URL")
    
    # Tushare配置
    tushare_token: str = Field(default="", env="TUSHARE_TOKEN")
    
    # OpenAI配置
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", env="OPENAI_BASE_URL")
    
    # Anthropic配置
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    
    # Google配置
    google_api_key: str = Field(default="", env="GOOGLE_API_KEY")
    
    # 千问配置
    qwen_api_key: str = Field(default="", env="QWEN_API_KEY")
    qwen_base_url: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1", env="QWEN_BASE_URL")
    
    # 应用设置
    app_name: str = Field(default="量化交易回测系统", env="APP_NAME")
    app_version: str = Field(default="1.0.0", env="APP_VERSION")
    debug: bool = Field(default=True, env="DEBUG")
    
    # 文件路径
    output_dir: str = Field(default="./output", env="OUTPUT_DIR")
    reports_dir: str = Field(default="./reports", env="REPORTS_DIR")
    data_dir: str = Field(default="./data", env="DATA_DIR")
    
    # 默认设置
    default_initial_capital: float = Field(default=100000, env="DEFAULT_INITIAL_CAPITAL")
    default_commission: float = Field(default=0.001, env="DEFAULT_COMMISSION")
    default_risk_percent: float = Field(default=0.02, env="DEFAULT_RISK_PERCENT")
    
    # 默认ETF资产代码 (可转债ETF,军工ETF,沪深300ETF,信用债ETF,30年国债ETF,机器人ETF,芯片ETF,化工ETF,黄金ETF,恒生科技ETF)
    default_etf_assets: str = Field(
        default="123058.SZ\n512660.SH\n510300.SH\n511260.SH\n511090.SH\n562500.SH\n588000.SH\n516220.SH\n518800.SH\n513180.SH",
        env="DEFAULT_ETF_ASSETS"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# 全局配置实例
config = APIConfig()

class LLMProvider:
    """大模型提供商枚举"""
    DEEPSEEK = "DeepSeek"
    OPENAI = "OpenAI"
    ANTHROPIC = "Anthropic"
    GOOGLE = "Google"
    QWEN = "千问"

def get_llm_config(provider: str) -> Dict[str, str]:
    """获取指定大模型提供商的配置"""
    configs = {
        LLMProvider.DEEPSEEK: {
            "api_key": config.deepseek_api_key,
            "base_url": config.deepseek_base_url,
            "model": "deepseek-chat"
        },
        LLMProvider.OPENAI: {
            "api_key": config.openai_api_key,
            "base_url": config.openai_base_url,
            "model": "gpt-3.5-turbo"
        },
        LLMProvider.ANTHROPIC: {
            "api_key": config.anthropic_api_key,
            "base_url": "",
            "model": "claude-3-sonnet-20240229"
        },
        LLMProvider.GOOGLE: {
            "api_key": config.google_api_key,
            "base_url": "",
            "model": "gemini-pro"
        },
        LLMProvider.QWEN: {
            "api_key": config.qwen_api_key,
            "base_url": config.qwen_base_url,
            "model": "qwen-plus"
        }
    }
    return configs.get(provider, {})

def validate_api_key(provider: str) -> bool:
    """验证API密钥是否有效"""
    llm_config = get_llm_config(provider)
    return bool(llm_config.get("api_key"))

def create_directories():
    """创建必要的目录"""
    directories = [config.output_dir, config.reports_dir, config.data_dir]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# 初始化时创建目录
create_directories()