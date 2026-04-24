"""
主程序入口（Short CoT）
"""
import argparse
import sys

from .config import Config
from .api_client import OllamaAPIClient
from .prompt_builder import PromptBuilder
from .data_processor import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="使用 Ollama (如本地 qwen2.5:7b) 生成短CoT数据")
    parser.add_argument("--input", "-i", type=str, default="../train_prompt_formatted.json",
                       help="输入数据文件路径（默认: ../train_prompt_formatted.json）")
    parser.add_argument("--output", "-o", type=str, default="train_short_cot.json",
                       help="输出文件路径（默认: train_short_cot.json）")
    parser.add_argument("--model", type=str, default=None, help="模型名称（默认: qwen2.5:7b）")
    parser.add_argument("--start", type=int, default=0, help="起始索引（默认: 0）")
    parser.add_argument("--end", type=int, default=None, help="结束索引（默认: 处理全部）")
    parser.add_argument("--delay", type=float, default=None, help=f"API调用延迟秒（默认: {Config.API_DELAY}）")
    parser.add_argument("--max-tokens", type=int, default=None, help=f"最大生成token数（默认: {Config.MAX_TOKENS}）")
    parser.add_argument("--temperature", type=float, default=None, help=f"温度参数（默认: {Config.TEMPERATURE}）")
    parser.add_argument("--max-retries", type=int, default=None, help=f"最大重试次数（默认: {Config.MAX_RETRIES}）")
    parser.add_argument("--save-interval", type=int, default=None, help=f"保存间隔（默认: {Config.SAVE_INTERVAL}）")
    parser.add_argument("--show-stream", action="store_true", default=None, help="显示流式调试信息")
    parser.add_argument("--no-show-stream", action="store_true", default=None, help="关闭流式调试信息")

    args = parser.parse_args()

    if args.model:
        Config.set_model(args.model)

    if args.max_tokens:
        Config.MAX_TOKENS = args.max_tokens
    if args.temperature:
        Config.TEMPERATURE = args.temperature
    if args.show_stream:
        Config.SHOW_STREAM_DEBUG = True
    elif args.no_show_stream:
        Config.SHOW_STREAM_DEBUG = False

    try:
        Config.validate()
    except ValueError as e:
        print(f"配置错误: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        api_client = OllamaAPIClient()
        prompt_builder = PromptBuilder()
        processor = DataProcessor(api_client, prompt_builder)
    except Exception as e:
        print(f"初始化失败: {e}", file=sys.stderr)
        sys.exit(1)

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

