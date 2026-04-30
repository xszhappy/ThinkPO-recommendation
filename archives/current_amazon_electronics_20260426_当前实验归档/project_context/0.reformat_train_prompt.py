"""
重新格式化 train_prompt.json 文件
将字符串格式的 candidates 和 history 转换为更有条理的结构
同时将ID重新排序为从0开始的连续编号
"""
import json
import re
import sys
from typing import Dict, Any, List


def parse_numbered_list(text: str) -> Dict[str, str]:
    """
    解析编号列表字符串，转换为字典
    
    例如: "1). item1 2). item2 3). item3"
    转换为: {"1": "item1", "2": "item2", "3": "item3"}
    
    Args:
        text: 编号列表字符串
    
    Returns:
        字典，键为编号，值为对应的文本
    """
    if not text or not isinstance(text, str):
        return {}
    
    # 使用正则表达式匹配 "数字). 内容" 的模式
    # 匹配模式：数字 + "). " + 内容（直到下一个 "数字). " 或字符串结束）
    # 使用非贪婪匹配，确保正确分割
    pattern = r'(\d+)\)\.\s+(.+?)(?=\s+\d+\)\.\s+|$)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    result = {}
    for number, content in matches:
        # 清理内容：去除首尾空白
        content = content.strip()
        if content:
            result[number] = content
    
    return result


def parse_history_to_list(text: str) -> List[str]:
    """
    解析历史记录字符串，转换为列表
    
    例如: "1). item1 2). item2 3). item3"
    转换为: ["item1", "item2", "item3"]
    
    Args:
        text: 历史记录字符串
    
    Returns:
        列表，包含所有历史项
    """
    if not text or not isinstance(text, str):
        return []
    
    # 使用正则表达式匹配 "数字). 内容" 的模式
    # 匹配模式：数字 + "). " + 内容（直到下一个 "数字). " 或字符串结束）
    pattern = r'\d+\)\.\s+(.+?)(?=\s+\d+\)\.\s+|$)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    # 清理并返回列表
    result = [match.strip() for match in matches if match.strip()]
    return result


def reformat_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    重新格式化数据项，并将ID重新排序为从0开始的连续编号
    
    Args:
        data: 原始数据项
    
    Returns:
        格式化后的数据项（ID从"0"开始连续编号）
    """
    formatted = {}
    
    # 尝试按数字顺序排序键，如果不是数字则保持原始顺序
    def sort_key(key):
        try:
            return int(key)
        except (ValueError, TypeError):
            return float('inf')  # 非数字键排在最后
    
    sorted_keys = sorted(data.keys(), key=sort_key)
    
    # 重新编号并格式化
    for new_idx, old_key in enumerate(sorted_keys):
        item = data[old_key]
        formatted_item = {}
        
        # 处理 history：转换为列表格式
        if "history" in item:
            history_str = item["history"]
            formatted_item["history"] = parse_history_to_list(history_str)
        
        # 处理 candidates：转换为字典格式
        if "candidates" in item:
            candidates_str = item["candidates"]
            formatted_item["candidates"] = parse_numbered_list(candidates_str)
        
        # 保留 answer 和其他字段
        if "answer" in item:
            formatted_item["answer"] = item["answer"]
        
        # 保留其他可能存在的字段（如 long_cot_reasoning）
        for field in item:
            if field not in ["history", "candidates", "answer"]:
                formatted_item[field] = item[field]
        
        # 使用新的连续编号作为键
        formatted[str(new_idx)] = formatted_item
    
    return formatted


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="重新格式化 train_prompt.json 文件")
    parser.add_argument("--input", "-i", type=str, default="test_prompt.json",
                       help="输入文件路径（默认: train_prompt.json）")
    parser.add_argument("--output", "-o", type=str, default="test_prompt_formatted.json",
                       help="输出文件路径（默认: train_prompt_formatted.json）")
    parser.add_argument("--backup", "-b", action="store_true",
                       help="是否创建原文件的备份")
    
    args = parser.parse_args()
    
    # 读取原始数据
    print(f"[读取] 正在读取文件: {args.input}")
    try:
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"[读取] ✓ 成功读取 {len(data)} 条数据")
    except FileNotFoundError:
        print(f"[错误] 文件不存在: {args.input}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[错误] JSON解析失败: {e}", file=sys.stderr)
        sys.exit(1)
    
    # 创建备份
    if args.backup:
        backup_file = args.input + ".backup"
        print(f"[备份] 正在创建备份: {backup_file}")
        try:
            with open(backup_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"[备份] ✓ 备份创建成功")
        except Exception as e:
            print(f"[警告] 备份创建失败: {e}", file=sys.stderr)
    
    # 重新格式化并重新排序ID
    print(f"[处理] 正在重新格式化数据并重新排序ID...")
    formatted_data = reformat_data(data)
    print(f"[处理] ✓ 格式化完成，ID已重新排序为从0开始的连续编号")
    
    # 保存格式化后的数据
    print(f"[保存] 正在保存到: {args.output}")
    try:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(formatted_data, f, ensure_ascii=False, indent=2)
        print(f"[保存] ✓ 保存成功")
    except Exception as e:
        print(f"[错误] 保存失败: {e}", file=sys.stderr)
        sys.exit(1)
    
    # 显示统计信息
    print(f"\n{'='*60}")
    print(f"[统计] 处理完成！")
    print(f"[统计] 总数据条数: {len(formatted_data)}")
    
    # 显示示例
    if formatted_data:
        first_key = "0"  # 现在第一个键总是"0"
        first_item = formatted_data[first_key]
        # 获取原始数据的第一个键（用于对比）
        original_first_key = list(data.keys())[0]
        print(f"\n[示例] 第一条数据格式化结果:")
        print(f"  原始ID: {original_first_key} -> 新ID: {first_key}")
        print(f"  原始 history 类型: {type(data[original_first_key].get('history', ''))}")
        print(f"  格式化后 history 类型: {type(first_item.get('history', []))}")
        print(f"  原始 candidates 类型: {type(data[original_first_key].get('candidates', ''))}")
        print(f"  格式化后 candidates 类型: {type(first_item.get('candidates', {}))}")
        print(f"\n  格式化后的 history (前3项):")
        history_list = first_item.get('history', [])
        for i, item in enumerate(history_list[:3], 1):
            print(f"    {i}. {item[:60]}..." if len(item) > 60 else f"    {i}. {item}")
        print(f"\n  格式化后的 candidates:")
        candidates_dict = first_item.get('candidates', {})
        for key, value in list(candidates_dict.items())[:3]:
            print(f"    {key}: {value[:60]}..." if len(value) > 60 else f"    {key}: {value}")
        
        # 显示ID范围
        if len(formatted_data) > 1:
            last_key = str(len(formatted_data) - 1)
            print(f"\n[ID范围] ID已重新排序: 0 到 {last_key} (共 {len(formatted_data)} 条)")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

