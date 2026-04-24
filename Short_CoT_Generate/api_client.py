"""
Ollama 模型客户端（Short CoT，使用本地 qwen2.5:7b 等）
"""
import json
import requests
from typing import Optional, Dict, Any
from .config import Config


class OllamaAPIClient:
    """基于本地 Ollama 的生成客户端"""

    def __init__(self, api_url: Optional[str] = None, model_name: Optional[str] = None):
        self.api_url = api_url or Config.OLLAMA_API_URL
        self.model_name = model_name or Config.MODEL_NAME
        if not self.api_url or not self.model_name:
            raise ValueError("请设置 OLLAMA_API_URL 和 MODEL_NAME")

    def _parse_content(self, content: Any) -> Dict[str, Any]:
        """
        尽量稳健地从返回内容中提取 JSON 对象
        - 如果 content 已经是 dict/list，直接返回/取首项
        - 如果是字符串，尝试去除围栏并解析
        """
        if content is None:
            raise ValueError("模型返回内容为空")

        if isinstance(content, dict):
            return content
        if isinstance(content, list):
            if len(content) == 1 and isinstance(content[0], dict):
                return content[0]
            raise ValueError(f"模型返回列表无法解析为单个对象，长度={len(content)}")

        raw = str(content).strip()
        if not raw:
            raise ValueError("模型返回内容为空字符串")

        if raw.startswith("```"):
            if raw.startswith("```json"):
                raw = raw[7:]
            else:
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = raw[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                decoder = json.JSONDecoder()
                try:
                    obj, _ = decoder.raw_decode(snippet)
                    return obj
                except Exception:
                    pass

        raise ValueError(f"无法解析模型返回的 JSON，内容前200字符: {raw[:200]}")

    def _stream_generate(self, payload: Dict[str, Any], timeout: Optional[int], idx: Optional[int], show_stream: bool) -> str:
        """
        流式读取 Ollama 返回，拼接 content；在调试模式下打印 chunk
        """
        resp = requests.post(self.api_url, json=payload, timeout=timeout or Config.API_TIMEOUT, stream=True)
        resp.raise_for_status()
        chunks = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = json.loads(line)
            except Exception:
                continue
            message = data.get("message") or {}
            part = message.get("content") or ""
            if part:
                chunks.append(part)
                if show_stream:
                    from tqdm import tqdm
                    import sys
                    prefix = f"[索引 {idx}] " if idx is not None else ""
                    tqdm.write(f"{prefix}stream_chunk: {part}", file=sys.stdout)
            if data.get("done"):
                break
        return "".join(chunks)

    def generate(self, prompt: str, max_tokens: Optional[int] = None, temperature: Optional[float] = None,
                 timeout: Optional[int] = None, show_stream: bool = False, idx: Optional[int] = None) -> Dict[str, Any]:
        """
        使用本地 Ollama 模型生成 JSON 响应；show_stream 控制流式调试
        """
        max_tokens = max_tokens or Config.MAX_TOKENS
        temperature = temperature if temperature is not None else Config.TEMPERATURE

        payload = {
            "model": self.model_name,
            "stream": bool(show_stream),
            "format": "json",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "options": {
                "temperature": temperature,
                "top_p": Config.TOP_P,
                "num_predict": max_tokens
            }
        }

        if show_stream:
            content = self._stream_generate(payload, timeout, idx, show_stream)
        else:
            resp = requests.post(self.api_url, json=payload, timeout=timeout or Config.API_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                message = data.get("message") or {}
                content = message.get("content") or data.get("content") or data
            else:
                content = data

        try:
            return self._parse_content(content)
        except Exception as e:
            raise ValueError(f"无法解析模型返回的 JSON，content 前500字符: {str(content)[:500]} | 错误: {e}")

    def generate_with_retry(self, prompt: str, max_retries: Optional[int] = None,
                            delay: Optional[float] = None, verbose: bool = True,
                            idx: Optional[int] = None, show_stream: bool = False, **kwargs) -> Dict[str, Any]:
        max_retries = max_retries or Config.MAX_RETRIES
        delay = delay or Config.API_DELAY
        last_err = None
        for attempt in range(max_retries):
            try:
                return self.generate(prompt, show_stream=show_stream, idx=idx, **kwargs)
            except Exception as e:
                last_err = e
                if verbose and idx is not None:
                    from tqdm import tqdm
                    import sys
                    tqdm.write(f"[索引 {idx}] 调用失败，第 {attempt+1}/{max_retries} 次: {str(e)[:100]}", file=sys.stdout)
                if attempt < max_retries - 1 and delay > 0:
                    import time
                    time.sleep(delay * (attempt + 1))
        raise last_err



