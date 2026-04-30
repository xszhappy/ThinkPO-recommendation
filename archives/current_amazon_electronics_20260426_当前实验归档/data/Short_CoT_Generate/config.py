"""
配置管理模块（Short CoT）
恢复为本地 Ollama (如 qwen2.5:7b) 调用
"""
import os
from typing import Optional


class Config:
    """配置类，管理所有配置参数（基于 Ollama 调用）"""

    # Ollama 配置
    OLLAMA_API_URL: str = os.getenv("OLLAMA_API_URL") or "http://127.0.0.1:11434/api/chat"
    MODEL_NAME: str = os.getenv("OLLAMA_MODEL") or "qwen2.5:7b"

    # 生成参数
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9

    # 处理参数
    API_TIMEOUT: int = 120  # 秒
    API_DELAY: float = 0.5  # 调用间隔
    MAX_RETRIES: int = 3
    SAVE_INTERVAL: int = 10

    # 调试参数（默认关闭流式调试，可用 --show-stream 开启）
    SHOW_STREAM_DEBUG: bool = False

    # 短CoT Prompt模板
    SHORT_COT_PROMPT_TEMPLATE: str = """You are a [dataset] recommendation system. Based on the user's behavior history, analyze in detail and recommend the most suitable item from the candidate items.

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
  "short_cot_reasoning": {
    "1": "User Profile Understanding: [your analysis]",
    "2": "Item Feature Analysis: [your analysis]",
    "3": "Matching Logic Reasoning: [your analysis]",
    "4": "Recommendation Decision: [your decision - MUST include the complete item name from candidates]"
  }
}

REQUIREMENTS:
- Output valid JSON only
- "short_cot_reasoning" must be a JSON object with keys "1", "2", "3", "4"
- Step 4 MUST contain the COMPLETE and EXACT item name from the candidates list (character-by-character match)"""

    @classmethod
    def validate(cls) -> bool:
        if not cls.MODEL_NAME:
            raise ValueError("请设置 MODEL_NAME")
        if not cls.OLLAMA_API_URL:
            raise ValueError("请设置 OLLAMA_API_URL")
        return True

    @classmethod
    def set_model(cls, model: str):
        cls.MODEL_NAME = model


