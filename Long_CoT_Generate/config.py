"""
配置管理模块
"""
import os
from typing import Optional


class Config:
    """配置类，管理所有配置参数"""
    
    # DeepSeek API配置
    # 默认API密钥：先读环境变量 DEEPSEEK_API_KEY，不存在时使用默认值
    DEEPSEEK_API_KEY: Optional[str] = os.getenv("DEEPSEEK_API_KEY") or "sk-20ee7b3f8aec4b5ba4c0b73a03c5a241"
    DEEPSEEK_API_BASE_URL: str = "https://api.deepseek.com/v1/chat/completions"
    MODEL_NAME: str = "deepseek-v4-pro"  # DeepSeek V4 Pro
    THINKING_TYPE: str = "disabled"  # 显式关闭 thinking 模式
    REASONING_EFFORT: Optional[str] = None
    
    # 生成参数
    MAX_TOKENS: int = 1024
    TEMPERATURE: float = 0.6
    
    # 处理参数
    API_DELAY: float = 1.0  # API调用之间的延迟（秒）
    MAX_RETRIES: int = 3  # 最大重试次数
    SAVE_INTERVAL: int = 10  # 每处理多少条数据保存一次
    API_TIMEOUT: int = 120  # API超时时间（秒）
    
    # 调试参数
    SHOW_STREAM_DEBUG: bool = True # 是否显示模型流式输出调试信息
    
    # 长CoT Prompt模板
    LONG_COT_PROMPT_TEMPLATE: str = """You are a [dataset] recommendation system. Based on the user's behavior history, analyze in detail and recommend the most suitable item from the candidate items.

User behavior history:
[history]

Candidate items:
[candidates]

Follow these steps for reasoning:
1. User Profile Understanding: Analyze the user's historical behavior to identify key preferences
2. Item Feature Analysis: Examine the attributes of each candidate item
3. Matching Logic Reasoning: Assess how well each item's features align with the user's preferences
4. Recommendation Decision: Determine the final recommendation based on the above reasoning. **CRITICAL**: You MUST include the COMPLETE and EXACT item name from the candidate items list in this step. The full item name must appear verbatim in your decision text.

JSON OUTPUT FORMAT:
{
  "long_cot_reasoning": {
    "1": "User Profile Understanding: [your analysis]",
    "2": "Item Feature Analysis: [your analysis]",
    "3": "Matching Logic Reasoning: [your analysis]",
    "4": "Recommendation Decision: [your decision - MUST include the complete item name from candidates]"
  }
}

REQUIREMENTS:
- Output valid JSON only
- "long_cot_reasoning" must be a JSON object with keys "1", "2", "3", "4"
- Step 4 MUST contain the COMPLETE and EXACT item name from the candidates list (character-by-character match)"""
    
    @classmethod
    def validate(cls) -> bool:
        """
        验证配置是否有效
        
        Returns:
            True if valid, raises ValueError otherwise
        """
        if not cls.DEEPSEEK_API_KEY:
            raise ValueError(
                "请设置DEEPSEEK_API_KEY环境变量或通过Config类设置API密钥"
            )
        return True
    
    @classmethod
    def set_api_key(cls, api_key: str):
        """设置API密钥"""
        cls.DEEPSEEK_API_KEY = api_key

