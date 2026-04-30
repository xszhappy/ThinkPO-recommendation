"""
主程序入口
"""
import argparse
import sys

from .config import Config
from .api_client import DeepSeekAPIClient
from .prompt_builder import PromptBuilder
from .data_processor import DataProcessor


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="使用DeepSeek-R1生成长CoT数据")
    parser.add_argument("--input", "-i", type=str, default="../train_prompt_formatted.json",
                       help="输入数据文件路径（默认: ../train_prompt_formatted.json）")
    parser.add_argument("--output", "-o", type=str, default="train_long_cot.json",
                       help="输出文件路径（默认: train_long_cot.json）")
    parser.add_argument("--api-key", type=str, default=None,
                       help="DeepSeek API密钥（也可通过环境变量DEEPSEEK_API_KEY设置，或使用config.py中的默认值）")
    parser.add_argument("--start", type=int, default=0,
                       help="起始索引（默认: 0）")
    parser.add_argument("--end", type=int, default=None,
                       help="结束索引（默认: 处理所有数据）")
    parser.add_argument("--delay", type=float, default=None,
                       help=f"API调用延迟（秒，默认: {Config.API_DELAY}）")
    parser.add_argument("--max-tokens", type=int, default=None,
                       help=f"最大生成token数（默认: {Config.MAX_TOKENS}）")
    parser.add_argument("--temperature", type=float, default=None,
                       help=f"温度参数（默认: {Config.TEMPERATURE}）")
    parser.add_argument("--max-retries", type=int, default=None,
                       help=f"最大重试次数（默认: {Config.MAX_RETRIES}）")
    parser.add_argument("--save-interval", type=int, default=None,
                       help=f"保存间隔（默认: {Config.SAVE_INTERVAL}）")
    parser.add_argument("--show-stream", action="store_true", default=None,
                       help="显示模型流式输出调试信息")
    parser.add_argument("--no-show-stream", action="store_true", default=None,
                       help="关闭模型流式输出调试信息")
    
    args = parser.parse_args()
    
    # 设置API密钥
    if args.api_key:
        Config.set_api_key(args.api_key)
    
    # 验证配置
    try:
        Config.validate()
    except ValueError as e:
        print(f"配置错误: {e}", file=sys.stderr)
        sys.exit(1)
    
    # 创建组件
    try:
        api_client = DeepSeekAPIClient()
        prompt_builder = PromptBuilder()
        processor = DataProcessor(api_client, prompt_builder)
    except Exception as e:
        print(f"初始化失败: {e}", file=sys.stderr)
        sys.exit(1)
    
    # 更新API客户端的生成参数（如果提供了命令行参数）
    if args.max_tokens:
        Config.MAX_TOKENS = args.max_tokens
    if args.temperature:
        Config.TEMPERATURE = args.temperature
    
    # 设置流式输出调试开关
    if args.show_stream:
        Config.SHOW_STREAM_DEBUG = True
    elif args.no_show_stream:
        Config.SHOW_STREAM_DEBUG = False
    
    # 处理数据集
    try:
        processor.process_dataset(
            input_file=args.input,
            output_file=args.output,
            start_idx=args.start,
            end_idx=args.end,
            delay=args.delay,
            max_retries=args.max_retries,
            save_interval=args.save_interval
        )
    except KeyboardInterrupt:
        print("\n\n用户中断，程序退出")
        sys.exit(0)
    except Exception as e:
        print(f"\n处理失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

