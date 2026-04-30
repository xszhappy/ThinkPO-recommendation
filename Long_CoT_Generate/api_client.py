"""
DeepSeek API客户端模块
"""
import json
import re
import time
import requests
from typing import Optional, Dict, Any
from .config import Config


class DeepSeekAPIClient:
    """DeepSeek API客户端"""
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, 
                 model: Optional[str] = None):
        """
        初始化API客户端
        
        Args:
            api_key: 覆盖使用的 API Key，默认取自 Config.DEEPSEEK_API_KEY
            base_url: 覆盖使用的 API 基础地址，默认取自 Config.DEEPSEEK_API_BASE_URL
            model: 覆盖使用的模型名称，默认取自 Config.MODEL_NAME
        """
        self.api_key = api_key or Config.DEEPSEEK_API_KEY
        self.base_url = base_url or Config.DEEPSEEK_API_BASE_URL
        self.model = model or Config.MODEL_NAME
        
        if not self.api_key:
            raise ValueError("请设置API密钥")
    
    def _parse_json_response(self, content: str) -> Dict[str, Any]:
        """
        解析API返回的JSON格式响应（使用JSON Output功能时，API会直接返回JSON）
        增强容错能力，支持多种格式的JSON响应
        
        Args:
            content: API返回的原始内容（应该是纯JSON字符串）
        
        Returns:
            解析后的JSON字典，包含 long_cot_reasoning 和 recommendation_decision
        """
        if not content or not content.strip():
            raise ValueError("API返回内容为空")
        
        original_content = content
        content = content.strip()
        
        # 方法1: 移除可能的markdown代码块标记
        if content.startswith("```json"):
            content = content[7:].strip()
        elif content.startswith("```"):
            content = content[3:].strip()
        if content.endswith("```"):
            content = content[:-3].strip()
        
        # 方法2: 尝试直接解析JSON
        try:
            parsed = json.loads(content)
            # 验证必需的字段（recommendation_decision现在是可选的，将从步骤4中提取）
            if "long_cot_reasoning" in parsed:
                # 验证long_cot_reasoning格式：应该是对象或字符串
                reasoning = parsed.get("long_cot_reasoning")
                if isinstance(reasoning, dict):
                    # 已经是对象格式，直接返回
                    return parsed
                elif isinstance(reasoning, str):
                    # 字符串格式，保持原样（后续会由data_processor拆分）
                    return parsed
                else:
                    # 格式不正确，转换为字符串
                    parsed["long_cot_reasoning"] = str(reasoning) if reasoning else ""
                    return parsed
            else:
                # 如果缺少字段，尝试补充默认值
                result = {}
                result["long_cot_reasoning"] = parsed.get("long_cot_reasoning", {})
                # recommendation_decision不由接口单独返回，统一从步骤4提取
                return result
        except json.JSONDecodeError:
            pass
        
        # 方法3: 提取JSON对象（支持嵌套的大括号，考虑字符串中的大括号和转义）
        try:
            # 查找第一个 { 的位置
            start_idx = content.find('{')
            if start_idx == -1:
                raise ValueError("未找到JSON对象开始标记")
            
            # 提取JSON：处理字符串中的转义字符
            brace_count = 0
            in_string = False
            escape_next = False
            
            for i in range(start_idx, len(content)):
                char = content[i]
                
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            json_str = content[start_idx:i+1]
                            try:
                                parsed = json.loads(json_str)
                                # 验证必需的字段
                                result = {}
                                result["long_cot_reasoning"] = parsed.get("long_cot_reasoning", "")
                                result["recommendation_decision"] = parsed.get("recommendation_decision", "")
                                return result
                            except json.JSONDecodeError as json_err:
                                # 如果JSON解析失败，尝试修复常见问题
                                # 例如：未转义的换行符、控制字符等
                                try:
                                    # 尝试修复未转义的换行符（在字符串值中）
                                    fixed_json = re.sub(r':\s*"([^"]*)\n([^"]*)"', r': "\1\\n\2"', json_str)
                                    parsed = json.loads(fixed_json)
                                    result = {}
                                    result["long_cot_reasoning"] = parsed.get("long_cot_reasoning", "")
                                    result["recommendation_decision"] = parsed.get("recommendation_decision", "")
                                    return result
                                except:
                                    pass
                            break
        except Exception:
            pass
        
        # 方法4: 尝试修复常见的JSON问题
        try:
            # 移除可能的BOM标记
            if content.startswith('\ufeff'):
                content = content[1:]
            
            # 尝试修复未闭合的字符串
            # 如果最后一个字符不是}，尝试添加
            if not content.rstrip().endswith('}'):
                # 尝试找到最后一个字段
                last_brace = content.rfind('}')
                if last_brace > 0:
                    content = content[:last_brace+1]
            
            parsed = json.loads(content)
            result = {}
            result["long_cot_reasoning"] = parsed.get("long_cot_reasoning", "")
            result["recommendation_decision"] = parsed.get("recommendation_decision", "")
            return result
        except json.JSONDecodeError:
            pass
        
        # 方法5: 尝试使用正则表达式提取字段（处理转义字符）
        try:
            # 更宽松的正则表达式，支持多行和转义字符
            # 提取 long_cot_reasoning（支持多行字符串）
            reasoning_patterns = [
                r'"long_cot_reasoning"\s*:\s*"((?:[^"\\]|\\.|\\n|\\r|\\t)*)"',  # 标准转义
                r'"long_cot_reasoning"\s*:\s*"([^"]*)"',  # 简单匹配
                r'"long_cot_reasoning"\s*:\s*"((?:.|\n)*?)"(?=\s*[,}])',  # 非贪婪匹配
            ]
            
            reasoning_match = None
            for pattern in reasoning_patterns:
                reasoning_match = re.search(pattern, content, re.DOTALL)
                if reasoning_match:
                    break
            
            # 提取 recommendation_decision
            decision_patterns = [
                r'"recommendation_decision"\s*:\s*"((?:[^"\\]|\\.|\\n|\\r|\\t)*)"',
                r'"recommendation_decision"\s*:\s*"([^"]*)"',
                r'"recommendation_decision"\s*:\s*"((?:.|\n)*?)"(?=\s*[,}])',
            ]
            
            decision_match = None
            for pattern in decision_patterns:
                decision_match = re.search(pattern, content, re.DOTALL)
                if decision_match:
                    break
            
            if reasoning_match or decision_match:
                result = {}
                if reasoning_match:
                    # 处理转义字符
                    reasoning_text = reasoning_match.group(1)
                    reasoning_text = reasoning_text.replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')
                    reasoning_text = reasoning_text.replace('\\"', '"').replace('\\\\', '\\')
                    result["long_cot_reasoning"] = reasoning_text
                else:
                    result["long_cot_reasoning"] = ""
                
                if decision_match:
                    decision_text = decision_match.group(1)
                    decision_text = decision_text.replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')
                    decision_text = decision_text.replace('\\"', '"').replace('\\\\', '\\')
                    result["recommendation_decision"] = decision_text
                else:
                    result["recommendation_decision"] = ""
                
                return result
        except Exception as e:
            # 如果正则提取也失败，继续到下一个方法
            pass
        
        # 方法6: 如果所有方法都失败，尝试手动构建JSON结构
        # 这是最后的容错措施
        try:
            # 尝试查找是否有明显的字段分隔
            reasoning_start = original_content.find("long_cot_reasoning")
            decision_start = original_content.find("recommendation_decision")
            
            result = {"long_cot_reasoning": "", "recommendation_decision": ""}
            
            if reasoning_start != -1:
                # 尝试提取reasoning内容
                reasoning_text = original_content[reasoning_start:]
                # 查找第一个冒号后的内容
                colon_idx = reasoning_text.find(':')
                if colon_idx != -1:
                    reasoning_text = reasoning_text[colon_idx+1:].strip()
                    # 移除引号
                    if reasoning_text.startswith('"'):
                        reasoning_text = reasoning_text[1:]
                    if reasoning_text.endswith('"'):
                        reasoning_text = reasoning_text[:-1]
                    result["long_cot_reasoning"] = reasoning_text[:5000] if len(reasoning_text) > 5000 else reasoning_text
            
            if decision_start != -1:
                # 尝试提取decision内容
                decision_text = original_content[decision_start:]
                colon_idx = decision_text.find(':')
                if colon_idx != -1:
                    decision_text = decision_text[colon_idx+1:].strip()
                    if decision_text.startswith('"'):
                        decision_text = decision_text[1:]
                    if decision_text.endswith('"'):
                        decision_text = decision_text[:-1]
                    result["recommendation_decision"] = decision_text[:1000] if len(decision_text) > 1000 else decision_text
            
            if result["long_cot_reasoning"] or result["recommendation_decision"]:
                return result
        except Exception:
            pass
        
        # 方法7: 最后的容错措施 - 返回原始内容
        return {
            "long_cot_reasoning": original_content[:5000] if len(original_content) > 5000 else original_content,
            "recommendation_decision": "Unable to parse recommendation decision from response. Original content length: " + str(len(original_content))
        }
    
    def generate(self, prompt: str, max_tokens: Optional[int] = None, 
                 temperature: Optional[float] = None, timeout: Optional[int] = None,
                 show_stream: bool = None, idx: Optional[int] = None) -> Dict[str, Any]:
        """
        调用API生成JSON格式响应（支持流式输出）
        
        Args:
            prompt: 输入prompt
            max_tokens: 最大生成token数
            temperature: 温度参数
            timeout: 超时时间（秒）
            show_stream: 是否显示流式输出调试信息，None则使用Config.SHOW_STREAM_DEBUG
            idx: 当前处理的索引（用于显示）
        
        Returns:
            解析后的JSON字典，包含 long_cot_reasoning 和 recommendation_decision
        """
        max_tokens = max_tokens or Config.MAX_TOKENS
        temperature = temperature or Config.TEMPERATURE
        timeout = timeout or Config.API_TIMEOUT
        show_stream = show_stream if show_stream is not None else Config.SHOW_STREAM_DEBUG
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        data = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,  # 启用流式输出
            "response_format": {
                "type": "json_object"
            }
        }

        thinking_type = getattr(Config, "THINKING_TYPE", None)
        if thinking_type:
            data["thinking"] = {"type": thinking_type}

        reasoning_effort = getattr(Config, "REASONING_EFFORT", None)
        if reasoning_effort and thinking_type != "disabled":
            data["reasoning_effort"] = reasoning_effort
        
        try:
            response = requests.post(
                self.base_url, 
                headers=headers, 
                json=data, 
                timeout=timeout,
                stream=True  # 启用流式响应
            )
            response.raise_for_status()
            
            # 处理流式响应
            full_content = ""
            if show_stream and idx is not None:
                from tqdm import tqdm
                import sys
                tqdm.write(f"\n[索引 {idx}] 模型实时输出:", file=sys.stdout)
                tqdm.write("=" * 60, file=sys.stdout)
            
            # 逐行读取流式响应（SSE格式）
            buffer = ""
            line_count = 0
            max_lines = 10000  # 防止无限循环
            for line in response.iter_lines(decode_unicode=True, chunk_size=8192):
                line_count += 1
                if line_count > max_lines:
                    break
                    
                if line:
                    try:
                        # 处理SSE格式：每行以 "data: " 开头
                        if line.startswith('data: '):
                            data_str = line[6:].strip()  # 移除 "data: " 前缀并去除空白
                            
                            if data_str == '[DONE]':
                                break
                            
                            if data_str:
                                try:
                                    chunk_data = json.loads(data_str)
                                    if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                                        delta = chunk_data["choices"][0].get("delta", {})
                                        content_delta = delta.get("content", "")
                                        if content_delta:
                                            full_content += content_delta
                                            # 实时显示输出
                                            if show_stream and idx is not None:
                                                from tqdm import tqdm
                                                import sys
                                                sys.stdout.write(content_delta)
                                                sys.stdout.flush()
                                except json.JSONDecodeError as json_err:
                                    # 忽略无效JSON块
                                    if show_stream and idx is not None:
                                        from tqdm import tqdm
                                        import sys
                                        tqdm.write(f"\n[警告] JSON块解析失败，跳过: {str(json_err)[:50]}", file=sys.stdout)
                                    continue
                                except Exception as chunk_err:
                                    # 其他错误也忽略，继续处理
                                    continue
                    except UnicodeDecodeError as decode_err:
                        # 忽略解码错误，尝试使用错误处理策略
                        try:
                            line_str = line.decode('utf-8', errors='replace')
                            if line_str.startswith('data: '):
                                data_str = line_str[6:].strip()
                                if data_str and data_str != '[DONE]':
                                    try:
                                        chunk_data = json.loads(data_str)
                                        if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                                            delta = chunk_data["choices"][0].get("delta", {})
                                            content_delta = delta.get("content", "")
                                            if content_delta:
                                                full_content += content_delta
                                    except:
                                        pass
                        except:
                            continue
                    except Exception as line_err:
                        # 其他行处理错误，继续处理下一行
                        continue
            
            if show_stream and idx is not None:
                from tqdm import tqdm
                import sys
                tqdm.write("\n" + "=" * 60, file=sys.stdout)
                tqdm.write(f"[索引 {idx}] 模型输出完成，正在解析JSON...", file=sys.stdout)
            
            # 检查content是否为空
            if not full_content or not full_content.strip():
                # 如果流式响应没有内容，可能是API返回了非流式响应，尝试直接解析response
                try:
                    if hasattr(response, 'text') and response.text:
                        # 尝试解析非流式响应
                        result = response.json()
                        if "choices" in result and len(result["choices"]) > 0:
                            content = result["choices"][0]["message"]["content"]
                            if content:
                                full_content = content
                except:
                    pass
                
                if not full_content or not full_content.strip():
                    raise ValueError("API返回的content为空，可能是JSON Output功能的问题，请检查prompt中是否包含'json'字样")
            
            # 尝试解析JSON格式的响应
            try:
                parsed_result = self._parse_json_response(full_content)
                # 验证解析结果
                if not isinstance(parsed_result, dict):
                    raise ValueError("解析结果不是字典类型")
                if "long_cot_reasoning" not in parsed_result:
                    raise ValueError("解析结果缺少必需字段: long_cot_reasoning")
                # recommendation_decision不由接口单独返回，统一从步骤4提取
                return parsed_result
            except Exception as e:
                # 如果解析失败，记录信息用于调试
                error_msg = f"JSON解析失败: {str(e)[:200]}"
                
                # 尝试最后一次解析（使用容错解析）
                try:
                    fallback_result = self._parse_json_response(full_content)
                    # 验证fallback结果
                    if isinstance(fallback_result, dict) and "long_cot_reasoning" in fallback_result:
                        if show_stream and idx is not None:
                            from tqdm import tqdm
                            import sys
                            tqdm.write(f"[索引 {idx}] ⚠ 使用容错解析成功", file=sys.stdout)
                        return fallback_result
                except Exception as fallback_err:
                    pass
                
                # 如果所有解析都失败，记录信息并抛出异常
                if show_stream and idx is not None:
                    from tqdm import tqdm
                    import sys
                    tqdm.write(f"[索引 {idx}] ✗ JSON解析失败", file=sys.stdout)
                    if len(full_content) > 200:
                        tqdm.write(f"内容前200字符: {full_content[:200]}", file=sys.stdout)
                    else:
                        tqdm.write(f"完整内容: {full_content}", file=sys.stdout)
                
                if len(full_content) > 500:
                    error_msg += f"\n内容前500字符: {full_content[:500]}"
                else:
                    error_msg += f"\n完整内容: {full_content}"
                raise ValueError(error_msg)
        
        except requests.exceptions.Timeout as e:
            raise Exception(f"API调用超时: {str(e)}")
        except requests.exceptions.ConnectionError as e:
            raise Exception(f"API连接错误: {str(e)}")
        except requests.exceptions.HTTPError as e:
            if hasattr(e.response, 'status_code'):
                if e.response.status_code == 429:
                    raise Exception(f"API调用频率限制，请稍后重试: {str(e)}")
                elif e.response.status_code == 401:
                    raise Exception(f"API密钥无效: {str(e)}")
                else:
                    raise Exception(f"API HTTP错误 ({e.response.status_code}): {str(e)}")
            else:
                raise Exception(f"API HTTP错误: {str(e)}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"API调用失败: {str(e)}")
    
    def generate_with_retry(self, prompt: str, max_retries: Optional[int] = None,
                            delay: Optional[float] = None, verbose: bool = True,
                            idx: Optional[int] = None, show_stream: bool = None, **kwargs) -> Dict[str, Any]:
        """
        带重试机制的生成方法
        
        Args:
            prompt: 输入prompt
            max_retries: 最大重试次数
            delay: 重试延迟（秒）
            verbose: 是否显示详细信息
            idx: 当前处理的索引（用于显示）
            **kwargs: 传递给generate方法的其他参数
        
        Returns:
            解析后的JSON字典，包含 long_cot_reasoning 和 recommendation_decision
        
        Raises:
            Exception: 如果所有重试都失败
        """
        max_retries = max_retries or Config.MAX_RETRIES
        delay = delay or Config.API_DELAY
        
        from tqdm import tqdm
        import sys
        
        last_exception = None
        for retry in range(max_retries):
            try:
                if verbose and idx is not None and retry > 0:
                    tqdm.write(f"[索引 {idx}] 重试第 {retry} 次...", file=sys.stdout)
                return self.generate(prompt, show_stream=show_stream, idx=idx, **kwargs)
            except Exception as e:
                last_exception = e
                if retry < max_retries - 1:
                    wait_time = delay * (retry + 1)
                    if verbose and idx is not None:
                        tqdm.write(f"[索引 {idx}] API调用失败，{wait_time:.1f}秒后重试... (错误: {str(e)[:50]})", file=sys.stdout)
                    time.sleep(wait_time)
                elif verbose and idx is not None:
                    tqdm.write(f"[索引 {idx}] API调用失败，已达最大重试次数", file=sys.stdout)
        
        raise Exception(f"API调用失败，已重试{max_retries}次: {str(last_exception)}")

