"""
Prompt构建模块
"""
from .config import Config


class PromptBuilder:
    """Prompt构建器"""
    
    def __init__(self, template: str = None, dataset: str = "recommendation"):
        """
        初始化Prompt构建器
        
        Args:
            template: Prompt模板，如果为None则使用Config中的默认模板
            dataset: 数据集名称
        """
        self.template = template or Config.LONG_COT_PROMPT_TEMPLATE
        self.dataset = dataset
    
    def build(self, history, candidates, dataset: str = None) -> str:
        """
        构建长CoT生成prompt
        
        Args:
            history: 用户行为历史（可以是列表或字符串）
            candidates: 候选物品列表（可以是字典或字符串）
            dataset: 数据集名称，如果为None则使用初始化时的dataset
        
        Returns:
            完整的prompt字符串
        """
        dataset = dataset or self.dataset
        
        # 处理 history：如果是列表，转换为格式化字符串
        if isinstance(history, list):
            history_str = "\n".join([f"{i+1}). {item}" for i, item in enumerate(history)])
        else:
            history_str = str(history)
        
        # 处理 candidates：如果是字典，转换为格式化字符串
        if isinstance(candidates, dict):
            candidates_str = "\n".join([f"{key}). {value}" for key, value in candidates.items()])
        else:
            candidates_str = str(candidates)
        
        prompt = self.template.replace("[dataset]", dataset)
        prompt = prompt.replace("[history]", history_str)
        prompt = prompt.replace("[candidates]", candidates_str)
        return prompt
    
    def set_template(self, template: str):
        """设置新的prompt模板"""
        self.template = template
    
    def set_dataset(self, dataset: str):
        """设置数据集名称"""
        self.dataset = dataset

