"""
Prompt构建模块（Short CoT）
"""
from .config import Config


class PromptBuilder:
    """Prompt构建器"""

    def __init__(self, template: str = None, dataset: str = "recommendation"):
        self.template = template or Config.SHORT_COT_PROMPT_TEMPLATE
        self.dataset = dataset

    def build(self, history, candidates, dataset: str = None) -> str:
        dataset = dataset or self.dataset

        # history 格式化
        if isinstance(history, list):
            history_str = "\n".join([f"{i+1}). {item}" for i, item in enumerate(history)])
        else:
            history_str = str(history)

        # candidates 格式化
        if isinstance(candidates, dict):
            candidates_str = "\n".join([f"{key}). {value}" for key, value in candidates.items()])
        else:
            candidates_str = str(candidates)

        prompt = self.template.replace("[dataset]", dataset)
        prompt = prompt.replace("[history]", history_str)
        prompt = prompt.replace("[candidates]", candidates_str)
        return prompt

    def set_template(self, template: str):
        self.template = template

    def set_dataset(self, dataset: str):
        self.dataset = dataset

