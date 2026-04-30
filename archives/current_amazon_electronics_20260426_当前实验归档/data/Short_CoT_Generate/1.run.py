import sys
import os

# 便于作为独立脚本运行
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)



if __name__ == "__main__":
    from Short_CoT_Generate.main import main
    main()

