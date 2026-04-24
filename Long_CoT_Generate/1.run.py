"""
运行脚本 - 直接运行此文件即可
使用方法: python run.py [参数]
"""
import sys
import os

# 添加父目录到路径，以便可以导入Long_CoT_Generate模块
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# 导入并运行主函数
if __name__ == "__main__":
    from Long_CoT_Generate.main import main
    main()
