"""
数据加载和保存模块
"""
import json
import os
from typing import Dict, Any, Optional


class DataLoader:
    """数据加载器"""
    
    @staticmethod
    def load_json(file_path: str) -> Dict[str, Any]:
        """
        加载JSON文件
        
        Args:
            file_path: JSON文件路径
        
        Returns:
            加载的数据字典
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def save_json(data: Dict[str, Any], file_path: str, indent: int = 2, sort_keys: bool = True):
        """
        保存数据到JSON文件
        
        Args:
            data: 要保存的数据
            file_path: 输出文件路径
            indent: JSON缩进
            sort_keys: 是否按键排序（默认True，按数字顺序排序）
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
        
        # 如果需要排序，按数字顺序排序键
        if sort_keys and data:
            # 尝试将键转换为整数进行排序，如果失败则按字符串排序
            try:
                sorted_data = {k: data[k] for k in sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else float('inf'))}
            except (ValueError, TypeError):
                # 如果转换失败，按字符串排序
                sorted_data = {k: data[k] for k in sorted(data.keys())}
            data = sorted_data
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
    
    @staticmethod
    def load_or_create_json(file_path: str) -> Dict[str, Any]:
        """
        加载JSON文件，如果不存在则返回空字典
        
        Args:
            file_path: JSON文件路径
        
        Returns:
            加载的数据字典或空字典
        """
        if os.path.exists(file_path):
            return DataLoader.load_json(file_path)
        return {}
    
    @staticmethod
    def get_data_count(data: Dict[str, Any]) -> int:
        """
        获取数据条数
        
        Args:
            data: 数据字典
        
        Returns:
            数据条数
        """
        return len(data)

