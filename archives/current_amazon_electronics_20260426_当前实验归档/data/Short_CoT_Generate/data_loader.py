"""
数据加载和保存模块（Short CoT）
"""
import json
import os
from typing import Dict, Any


class DataLoader:
    """数据加载器"""

    @staticmethod
    def load_json(file_path: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def save_json(data: Dict[str, Any], file_path: str, indent: int = 2):
        os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else ".", exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)

    @staticmethod
    def load_or_create_json(file_path: str) -> Dict[str, Any]:
        if os.path.exists(file_path):
            return DataLoader.load_json(file_path)
        return {}

