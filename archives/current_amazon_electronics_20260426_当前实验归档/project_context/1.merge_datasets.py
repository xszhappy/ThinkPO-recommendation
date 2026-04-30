"""
数据集拼接脚本
将多个JSON格式的数据集文件合并，并重新排序ID（从0开始连续编号）

使用方法:
    python merge_datasets.py --input file1.json file2.json file3.json --output merged.json
    python merge_datasets.py --input dir1/*.json dir2/*.json --output merged.json
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Any
import glob


def load_json_file(file_path: str) -> Dict[str, Any]:
    """
    加载JSON文件
    
    Args:
        file_path: JSON文件路径
    
    Returns:
        解析后的JSON数据（字典格式）
    """
    print(f"正在加载: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if not isinstance(data, dict):
        raise ValueError(f"文件 {file_path} 的格式不正确，应为字典格式")
    
    print(f"  加载了 {len(data)} 条数据")
    return data


def merge_datasets(input_files: List[str]) -> Dict[str, Any]:
    """
    合并多个数据集文件
    
    Args:
        input_files: 输入文件路径列表
    
    Returns:
        合并后的数据集（字典格式，键为字符串数字）
    """
    merged_data = {}
    total_count = 0
    
    for file_path in input_files:
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在，跳过: {file_path}")
            continue
        
        data = load_json_file(file_path)
        
        # 将数据添加到合并结果中（保持原始键值）
        for key, value in data.items():
            merged_data[f"temp_{total_count}_{key}"] = value
            total_count += 1
    
    print(f"\n总共加载了 {total_count} 条数据")
    return merged_data


def reorder_ids(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    重新排序ID（从0开始连续编号）
    
    Args:
        data: 原始数据集（字典格式）
    
    Returns:
        重新排序后的数据集（键为"0", "1", "2", ...）
    """
    print("\n正在重新排序ID...")
    reordered_data = {}
    
    # 按照原始键的顺序重新编号
    for idx, (key, value) in enumerate(data.items()):
        new_key = str(idx)
        reordered_data[new_key] = value
    
    print(f"重新排序完成，共 {len(reordered_data)} 条数据")
    return reordered_data


def save_json_file(data: Dict[str, Any], output_path: str, indent: int = 2):
    """
    保存JSON文件
    
    Args:
        data: 要保存的数据
        output_path: 输出文件路径
        indent: JSON缩进（默认2）
    """
    print(f"\n正在保存到: {output_path}")
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    
    print(f"保存完成！共 {len(data)} 条数据")


def expand_globs(file_patterns: List[str]) -> List[str]:
    """
    展开glob模式，获取实际文件列表
    
    Args:
        file_patterns: 文件路径或glob模式列表
    
    Returns:
        展开后的文件路径列表
    """
    expanded_files = []
    for pattern in file_patterns:
        # 检查是否是glob模式
        if '*' in pattern or '?' in pattern or '[' in pattern:
            matched_files = glob.glob(pattern)
            if matched_files:
                expanded_files.extend(sorted(matched_files))
            else:
                print(f"警告: 没有匹配到文件: {pattern}")
        else:
            # 普通文件路径
            if os.path.exists(pattern):
                expanded_files.append(pattern)
            else:
                print(f"警告: 文件不存在: {pattern}")
    
    return expanded_files


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="合并多个JSON格式的数据集文件，并重新排序ID",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 合并多个文件
  python merge_datasets.py --input file1.json file2.json file3.json --output merged.json
  
  # 使用glob模式
  python merge_datasets.py --input "dir1/*.json" "dir2/*.json" --output merged.json
  
  # 合并特定目录下的文件
  python merge_datasets.py --input Long_CoT_Generate/train_long_cot_gt.json Short_CoT_Generate/train_short_cot_gt.json --output merged.json
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        nargs='+',
        required=True,
        help='输入文件路径列表（支持glob模式，如 *.json）'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='输出文件路径'
    )
    
    parser.add_argument(
        '--indent',
        type=int,
        default=2,
        help='JSON输出缩进（默认: 2）'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    print("=" * 60)
    print("数据集拼接工具")
    print("=" * 60)
    
    # 展开glob模式
    input_files = expand_globs(args.input)
    
    if not input_files:
        print("错误: 没有找到任何输入文件！")
        return
    
    print(f"\n找到 {len(input_files)} 个输入文件:")
    for f in input_files:
        print(f"  - {f}")
    
    # 合并数据集
    merged_data = merge_datasets(input_files)
    
    if not merged_data:
        print("错误: 没有加载到任何数据！")
        return
    
    # 重新排序ID
    reordered_data = reorder_ids(merged_data)
    
    # 保存结果
    save_json_file(reordered_data, args.output, args.indent)
    
    print("\n" + "=" * 60)
    print("拼接完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

