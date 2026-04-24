"""
StepX: 短CoT（Short Chain of Thought）数据生成模块
"""

__version__ = "1.0.0"

# 便于外部导入
from .config import Config
from .api_client import OllamaAPIClient
from .prompt_builder import PromptBuilder
from .data_loader import DataLoader
from .data_processor import DataProcessor

__all__ = [
    "Config",
    "OllamaAPIClient",
    "PromptBuilder",
    "DataLoader",
    "DataProcessor",
]

