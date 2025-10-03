"""
ETF代码映射表
包含常见ETF的代码和名称对应关系
"""

# ETF代码映射字典 - 根据实际使用的代码更新
ETF_MAPPING = {
    # 可转债ETF
    "可转债ETF": "511380.SH",  # 可转债ETF
    
    # 军工ETF
    "军工ETF": "512660.SH",  # 国泰中证军工ETF
    
    # 沪深300ETF
    "沪深300ETF": "510300.SH",  # 华泰柏瑞沪深300ETF
    
    # 信用债ETF
    "信用债ETF": "511190.SH",  # 信用债ETF
    
    # 30年国债ETF
    "30年国债ETF": "511090.SH",  # 30年国债ETF
    
    # 机器人ETF
    "机器人ETF": "562500.SH",  # 机器人ETF
    
    # 芯片ETF
    "芯片ETF": "588000.SH",  # 芯片ETF
    
    # 化工ETF
    "化工ETF": "516220.SH",  # 化工ETF
    
    # 黄金ETF
    "黄金ETF": "518800.SH",  # 华安黄金ETF
    
    # 恒生科技ETF
    "恒生科技ETF": "513180.SH",  # 恒生科技ETF
}

# 默认ETF资产列表 - 与实际使用的代码保持一致
DEFAULT_ETF_ASSETS = [
    "511380.SH",  # 可转债ETF
    "512660.SH",  # 军工ETF
    "510300.SH",  # 沪深300ETF
    "511190.SH",  # 信用债ETF
    "511090.SH",  # 30年国债ETF
    "562500.SH",  # 机器人ETF
    "588000.SH",  # 芯片ETF
    "516220.SH",  # 化工ETF
    "518800.SH",  # 黄金ETF
    "513180.SH",  # 恒生科技ETF
]

def get_etf_name(code: str) -> str:
    """根据ETF代码获取名称"""
    for name, etf_code in ETF_MAPPING.items():
        if etf_code == code:
            return name
    return code

def get_etf_code(name: str) -> str:
    """根据ETF名称获取代码"""
    return ETF_MAPPING.get(name, name)

def get_default_etf_string() -> str:
    """获取默认ETF资产代码字符串"""
    return "\n".join(DEFAULT_ETF_ASSETS)

def get_default_etf_display_string() -> str:
    """获取默认ETF资产的名称+代码显示字符串"""
    display_list = []
    for code in DEFAULT_ETF_ASSETS:
        name = get_etf_name(code)
        display_list.append(f"{name} ({code})")
    return "\n".join(display_list)

def get_etf_display_name(code: str) -> str:
    """根据ETF代码获取显示名称（名称+代码）"""
    name = get_etf_name(code)
    return f"{name} ({code})"