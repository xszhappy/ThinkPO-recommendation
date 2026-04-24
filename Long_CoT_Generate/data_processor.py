"""
数据处理模块
"""
import sys
import time
import re
from typing import Dict, Any, Optional
from tqdm import tqdm

from .api_client import DeepSeekAPIClient
from .prompt_builder import PromptBuilder
from .data_loader import DataLoader
from .config import Config


class DataProcessor:
    """数据处理器"""
    
    def __init__(self, api_client: DeepSeekAPIClient, prompt_builder: PromptBuilder):
        """
        初始化数据处理器
        
        Args:
            api_client: API客户端实例
            prompt_builder: Prompt构建器实例
        """
        self.api_client = api_client
        self.prompt_builder = prompt_builder
        self.data_loader = DataLoader()
    
    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        标准化文本：HTML 实体、转义字符、空白、大小写，便于模糊匹配
        """
        if text is None:
            return ""
        import html
        import codecs
        import re

        normalized = str(text)
        # 先进行 HTML 实体解码（涵盖 &quot; &amp; &apos; &lt; &gt; &reg; 等）
        normalized = html.unescape(normalized)
        # 处理转义的引号、unicode 等（例如 \" -> "）
        try:
            normalized = codecs.decode(normalized, "unicode_escape")
        except Exception:
            pass
        # 去除反斜杠类转义符的影响
        normalized = normalized.replace("\\\"", "\"").replace("\\'", "'").replace("\\\\", "\\")
        normalized = normalized.replace("\\", "")
        # 处理不间断空格
        normalized = normalized.replace("\u00a0", " ")
        # 去掉多余标点（保留字母数字空格）
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        # 折叠重复空白
        normalized = " ".join(normalized.split())
        return normalized.strip().lower()
    
    def _find_best_candidate(self, target_norm: str, candidates: Dict[str, str]) -> Optional[str]:
        """
        从候选中找到与规范化目标最接近的名称（宽松模糊匹配）
        
        Args:
            target_norm: 规范化后的目标文本
            candidates: 候选物品字典
        
        Returns:
            匹配到的候选物品名称，如果相似度足够高则返回，否则返回None
        """
        if not target_norm:
            return None
        from difflib import SequenceMatcher
        
        best = None
        best_score = 0.0
        
        for cand in candidates.values():
            c_norm = self._normalize_text(cand)
            if not c_norm:
                continue
            # 完全匹配
            if target_norm == c_norm:
                return cand
            # 包含关系打分（宽松：候选被包含或决策被包含均可）
            if c_norm in target_norm or target_norm in c_norm:
                score = max(len(c_norm), len(target_norm)) / max(len(target_norm), len(c_norm)) if max(len(target_norm), len(c_norm)) > 0 else 0
            else:
                # 序列相似度
                score = SequenceMatcher(None, target_norm, c_norm).ratio()
            if score > best_score:
                best_score = score
                best = cand
        # 放宽阈值，0.65 即可接受（应对长尾描述或多余词）
        return best if best_score >= 0.65 else None
    
    def process_single_item(self, item: Dict[str, Any], max_retries: Optional[int] = None,
                           delay: Optional[float] = None, idx: Optional[int] = None,
                           verbose: bool = True) -> Optional[Dict[str, str]]:
        """
        处理单条数据，生成长CoT推理和推荐决策
        
        Args:
            item: 数据项，包含history和candidates
            max_retries: 最大重试次数
            delay: 重试延迟
            idx: 当前处理的索引（用于显示）
            verbose: 是否显示详细信息
        
        Returns:
            包含 long_cot_reasoning 和 recommendation_decision 的字典，失败返回None
        """
        history = item.get("history", [])
        candidates = item.get("candidates", {})
        
        # 构建prompt
        prompt = self.prompt_builder.build(history, candidates)
        
        # 生成长CoT（带重试机制）
        try:
            result = self.api_client.generate_with_retry(
                prompt, 
                max_retries=max_retries or Config.MAX_RETRIES,
                delay=delay or Config.API_DELAY,
                verbose=verbose,
                idx=idx,
                show_stream=Config.SHOW_STREAM_DEBUG if verbose else False
            )
            if result:
                # 确保result包含必需的字段
                if "long_cot_reasoning" not in result:
                    result["long_cot_reasoning"] = {}
                
                # 从步骤4中提取recommendation_decision
                reasoning_data = result.get("long_cot_reasoning", {})
                step4_text = ""
                
                if isinstance(reasoning_data, dict):
                    step4_text = reasoning_data.get("4", "")
                elif isinstance(reasoning_data, str):
                    # 如果是字符串格式，尝试拆分
                    reasoning_steps = self._split_reasoning_into_steps(reasoning_data)
                    step4_text = reasoning_steps.get("4", "")
                
                # 从步骤4提取推荐名称
                extracted_recommendation = None
                if step4_text:
                    extracted_recommendation = self._extract_recommendation_from_step4(step4_text, candidates)
                
                if extracted_recommendation:
                    result["recommendation_decision"] = extracted_recommendation
                    if verbose and idx is not None:
                        tqdm.write(f"[索引 {idx}] ✓ 从步骤4中提取推荐: {extracted_recommendation[:50]}...", file=sys.stdout)
                else:
                    # 如果无法提取，回退到接口返回字段（兼容旧数据）
                    ai_recommendation = result.get("recommendation_decision", "")
                    if ai_recommendation and self._validate_recommendation(ai_recommendation, candidates):
                        result["recommendation_decision"] = ai_recommendation
                        if verbose and idx is not None:
                            tqdm.write(f"[索引 {idx}] ⚠ 使用接口返回的推荐（步骤4中未找到完整名称）", file=sys.stdout)
                    else:
                        # 如果都失败，尝试自动修正
                        if ai_recommendation:
                            corrected_decision = self._correct_recommendation(ai_recommendation, candidates)
                            if corrected_decision:
                                result["recommendation_decision"] = corrected_decision
                                if verbose and idx is not None:
                                    tqdm.write(f"[索引 {idx}] ⚠ 已自动修正推荐", file=sys.stdout)
                            else:
                                result["recommendation_decision"] = ""
                                if verbose and idx is not None:
                                    tqdm.write(f"[索引 {idx}] ⚠ 警告: 无法从步骤4中提取推荐，且接口返回推荐无效", file=sys.stdout)
                        else:
                            result["recommendation_decision"] = ""
                            if verbose and idx is not None:
                                tqdm.write(f"[索引 {idx}] ⚠ 警告: 无法从步骤4中提取推荐", file=sys.stdout)
                
                if verbose and idx is not None:
                    # 计算推理长度（可能是字符串或字典）
                    reasoning_data = result.get("long_cot_reasoning", "")
                    if isinstance(reasoning_data, dict):
                        reasoning_len = sum(len(str(v)) for v in reasoning_data.values())
                    else:
                        reasoning_len = len(str(reasoning_data))
                    decision_len = len(result.get("recommendation_decision", ""))
                    tqdm.write(f"[索引 {idx}] ✓ 生成成功 (推理: {reasoning_len} 字符, 决策: {decision_len} 字符)", file=sys.stdout)
            return result
        except KeyboardInterrupt:
            # 用户中断，直接抛出
            raise
        except Exception as e:
            if verbose and idx is not None:
                error_msg = str(e)[:200] if len(str(e)) > 200 else str(e)
                tqdm.write(f"[索引 {idx}] ✗ 生成失败: {error_msg}", file=sys.stdout)
            return None
    
    def _extract_recommendation_from_step4(self, step4_text: str, candidates: Dict[str, str]) -> Optional[str]:
        """
        从步骤4的文本中提取推荐物品名称，使用宽松的模糊匹配机制
        
        Args:
            step4_text: 步骤4的文本内容
            candidates: 候选物品字典
        
        Returns:
            匹配到的物品名称（模糊匹配），如果未找到则返回None
        """
        # 先对文本做标准化
        step4_text_norm = self._normalize_text(step4_text)

        if not step4_text_norm or not candidates:
            return None
        
        # 方法1: 直接完全匹配 - 检查候选名称是否出现在 step4 中
        # 先匹配较长 candidate（避免短名称提前命中）
        sorted_candidates = sorted(candidates.values(), key=len, reverse=True)
        
        for candidate_name in sorted_candidates:
            candidate_norm = self._normalize_text(candidate_name)
            if candidate_norm and candidate_norm in step4_text_norm:
                    return candidate_name
        
        # 方法2: 尝试提取引号中的内容，然后使用模糊匹配
        quoted_patterns = [
            r'["\']([^"\']+)["\']',  # 单引号或双引号
            r'item\s+["\']([^"\']+)["\']',  # item "xxx"
            r'candidate\s+["\']([^"\']+)["\']',  # candidate "xxx"
        ]
        
        for pattern in quoted_patterns:
            matches = re.findall(pattern, step4_text, re.IGNORECASE)
            for match in matches:
                match_norm = self._normalize_text(match.strip())
                best = self._find_best_candidate(match_norm, candidates)
                if best:
                    return best
        
        # 方法3: 尝试提取 "recommend" 或 "suggest" 后面的内容，然后使用模糊匹配
        recommend_patterns = [
            r'(?:recommend|suggest|choose|select)[\s:]+([^\.\n]+)',
            r'recommendation[:\s]+([^\.\n]+)',
            r'item\s+\d+[:\s]+([^\.\n]+)',
        ]
        
        for pattern in recommend_patterns:
            matches = re.findall(pattern, step4_text, re.IGNORECASE)
            for match in matches:
                match_norm = self._normalize_text(re.sub(r'^["\']|["\']$', '', match.strip()))
                best = self._find_best_candidate(match_norm, candidates)
                if best:
                    return best
        
        # 方法4: 对整个步骤4文本进行模糊匹配（兜底）
        return self._find_best_candidate(step4_text_norm, candidates)
    
    def _validate_recommendation(self, recommendation: str, candidates: Dict[str, str]) -> bool:
        """
        验证recommendation_decision是否准确匹配candidates中的某个项（使用模糊匹配）
        
        Args:
            recommendation: 接口返回的推荐决策
            candidates: 候选物品字典
        
        Returns:
            True if 匹配（完全匹配或模糊匹配相似度足够高）, False otherwise
        """
        if not recommendation:
            return False
        
        recommendation_norm = self._normalize_text(recommendation.strip())
        
        # 方法1: 直接完全匹配
        for candidate_value in candidates.values():
            if recommendation_norm == self._normalize_text(candidate_value):
                return True
        
        # 方法2: 检查是否包含"Candidate item X: "前缀，提取后面的物品名称
        if ":" in recommendation_norm:
            parts = recommendation_norm.split(":", 1)
            if len(parts) == 2:
                item_name = self._normalize_text(parts[1].strip())
                # 检查是否完全匹配某个candidate
                for candidate_value in candidates.values():
                    if item_name == self._normalize_text(candidate_value):
                        return True
                # 使用模糊匹配
                if self._find_best_candidate(item_name, candidates):
                        return True
        
        # 方法3: 使用模糊匹配验证
        if self._find_best_candidate(recommendation_norm, candidates):
                        return True
        
        return False
    
    def _correct_recommendation(self, recommendation: str, candidates: Dict[str, str]) -> Optional[str]:
        """
        尝试自动修正recommendation_decision，使其准确匹配candidates中的某个项（使用模糊匹配）
        
        Args:
            recommendation: 接口返回的推荐决策
            candidates: 候选物品字典
        
        Returns:
            修正后的推荐决策（匹配的candidate值），如果无法修正则返回None
        """
        if not recommendation:
            return None
        
        recommendation_norm = self._normalize_text(recommendation.strip())
        
        # 方法1: 尝试提取"Candidate item X: "后面的内容
        if ":" in recommendation_norm:
            parts = recommendation_norm.split(":", 1)
            if len(parts) == 2:
                item_name = self._normalize_text(parts[1].strip())
                # 检查是否完全匹配某个candidate
                for candidate_value in candidates.values():
                    if item_name == self._normalize_text(candidate_value):
                        return candidate_value
                # 使用模糊匹配
                best = self._find_best_candidate(item_name, candidates)
                if best:
                    return best
        
        # 方法2: 直接使用模糊匹配
        return self._find_best_candidate(recommendation_norm, candidates)
    
    def _split_reasoning_into_steps(self, reasoning_text: str) -> Dict[str, str]:
        """
        将long_cot_reasoning按照步骤拆分为数组格式
        
        Args:
            reasoning_text: 完整的推理文本
        
        Returns:
            字典，键为步骤编号（字符串），值为该步骤的内容
        """
        if not reasoning_text:
            return {}
        
        steps = {}
        
        # 方法1: 尝试匹配 "Step X: ..." 格式（最常用）
        step_matches = re.findall(r'Step\s+(\d+)[:：]\s*([^S]*(?=Step\s+\d+[:：]|$))', reasoning_text, re.DOTALL | re.IGNORECASE)
        
        if step_matches and len(step_matches) >= 2:
            for step_num, step_content in step_matches:
                step_content = step_content.strip()
                # 移除可能的步骤名称前缀（如果存在）
                step_content = re.sub(r'^(User Profile Understanding|Item Feature Analysis|Matching Logic Reasoning|Recommendation Decision)[:：]?\s*', '', step_content, flags=re.IGNORECASE)
                step_content = step_content.strip()
                if step_content:
                    steps[step_num] = step_content
        else:
            # 方法2: 按照步骤名称分割
            step_names = [
                ("1", "User Profile Understanding"),
                ("2", "Item Feature Analysis"),
                ("3", "Matching Logic Reasoning"),
                ("4", "Recommendation Decision")
            ]
            
            # 查找所有步骤名称的位置
            step_positions = []
            for step_num, step_name in step_names:
                # 尝试多种匹配模式
                patterns = [
                    rf'Step\s+{step_num}[:：]\s*{re.escape(step_name)}[:：]?\s*',
                    rf'{re.escape(step_name)}[:：]?\s*',
                    rf'Step\s+{step_num}[:：]\s*',
                ]
                
                for pattern in patterns:
                    match = re.search(pattern, reasoning_text, re.IGNORECASE)
                    if match:
                        step_positions.append((step_num, step_name, match.start(), match.end()))
                        break
            
            # 按照位置排序
            step_positions.sort(key=lambda x: x[2])
            
            # 提取每个步骤的内容
            for i, (step_num, step_name, start_pos, end_pos) in enumerate(step_positions):
                # 确定结束位置（下一个步骤的开始位置，或文本末尾）
                if i + 1 < len(step_positions):
                    end_content_pos = step_positions[i + 1][2]
                else:
                    end_content_pos = len(reasoning_text)
                
                step_content = reasoning_text[end_pos:end_content_pos].strip()
                if step_content:
                    steps[step_num] = step_content
        
        # 方法3: 如果仍然没有找到步骤，尝试按照数字编号分割
        if not steps:
            # 查找所有 "数字. " 或 "数字) " 开头的段落
            numbered_sections = re.findall(r'(\d+)[\.\)]\s+([^0-9]*(?=\d+[\.\)]\s+|$))', reasoning_text, re.DOTALL)
            if numbered_sections and len(numbered_sections) >= 2:
                for step_num, step_content in numbered_sections:
                    step_content = step_content.strip()
                    if step_content and len(step_content) > 20:  # 只保留有意义的段落
                        steps[step_num] = step_content
        
        # 方法4: 如果还是没有找到步骤，将整个内容作为步骤1
        if not steps:
            steps["1"] = reasoning_text.strip()
        
        return steps
    
    def process_dataset(self, input_file: str, output_file: str,
                       start_idx: int = 0, end_idx: Optional[int] = None,
                       delay: Optional[float] = None, max_retries: Optional[int] = None,
                       save_interval: Optional[int] = None):
        """
        处理整个数据集，生成长CoT数据
        
        Args:
            input_file: 输入JSON文件路径
            output_file: 输出JSON文件路径
            start_idx: 起始索引
            end_idx: 结束索引（不包含），None表示处理到最后
            delay: 每次API调用之间的延迟（秒）
            max_retries: 最大重试次数
            save_interval: 每处理多少条数据保存一次
        """
        delay = delay or Config.API_DELAY
        max_retries = max_retries or Config.MAX_RETRIES
        save_interval = save_interval or Config.SAVE_INTERVAL
        
        # 读取输入数据
        print(f"[初始化] 正在读取数据文件: {input_file}", flush=True)
        input_data = self.data_loader.load_json(input_file)
        
        # 确定处理范围
        total_items = len(input_data)
        if end_idx is None:
            end_idx = total_items
        
        print(f"[初始化] 总共 {total_items} 条数据，将处理索引 {start_idx} 到 {end_idx-1}", flush=True)
        
        # 加载已有结果（如果存在）
        results = self.data_loader.load_or_create_json(output_file)
        if results:
            print(f"[初始化] 发现已有输出文件，已加载 {len(results)} 条结果", flush=True)
        
        # 处理每条数据
        processed = 0
        failed = 0
        skipped = 0
        first_save = True  # 标记是否首次保存
        
        # 创建进度条，显示更多信息
        pbar = tqdm(
            range(start_idx, min(end_idx, total_items)), 
            desc="生成长CoT数据",
            unit="条",
            ncols=120,
            file=sys.stdout,
            dynamic_ncols=True
        )
        
        try:
            for idx in pbar:
                key = str(idx)
                
                # 跳过已处理的数据
                if key in results:
                    skipped += 1
                    pbar.set_postfix({
                        '成功': processed, 
                        '失败': failed, 
                        '跳过': skipped
                    })
                    continue
                
                item = input_data[key]
                
                # 更新进度条描述
                pbar.set_description(f"处理索引 {idx}")
                
                # 生成长CoT与推荐决策
                ai_result = self.process_single_item(
                    item, 
                    max_retries=max_retries, 
                    delay=delay,
                    idx=idx,
                    verbose=True
                )
                
                # 保存结果：合并原始数据与模型输出
                if ai_result:
                    # 创建新的数据项，保留原始字段并追加模型输出
                    result_item = {}
                    
                    # 保留原始字段（history, candidates, answer等）
                    # 按照指定顺序：history, candidates, answer, long_cot_reasoning, recommendation_decision
                    if "history" in item:
                        result_item["history"] = item["history"]
                    if "candidates" in item:
                        result_item["candidates"] = item["candidates"]
                    if "answer" in item:
                        result_item["answer"] = item["answer"]
                    
                    # 处理long_cot_reasoning：如果已经是对象格式则直接使用，否则按步骤拆分
                    reasoning_data = ai_result.get("long_cot_reasoning", "")
                    if isinstance(reasoning_data, dict):
                        # 接口输出已是对象格式，直接使用
                        result_item["long_cot_reasoning"] = reasoning_data
                    elif isinstance(reasoning_data, str):
                        # 接口输出为字符串格式，需要按步骤拆分
                        reasoning_steps = self._split_reasoning_into_steps(reasoning_data)
                        result_item["long_cot_reasoning"] = reasoning_steps
                    else:
                        # 其他情况，使用空字典
                        result_item["long_cot_reasoning"] = {}
                    
                    # 写入推荐决策
                    result_item["recommendation_decision"] = ai_result.get("recommendation_decision", "")
                    
                    results[key] = result_item
                    processed += 1
                    
                    # 实时保存每条数据到JSON文件（防止意外中断丢失数据，按ID数字顺序排序）
                    try:
                        self.data_loader.save_json(results, output_file, sort_keys=True)
                        # 首次保存时显示提示
                        if first_save:
                            tqdm.write(f"[保存] 开始实时保存到: {output_file}", file=sys.stdout)
                            first_save = False
                        # 每save_interval条显示一次保存进度提示，减少输出频率
                        if processed % save_interval == 0:
                            tqdm.write(f"[保存] 已实时保存 {processed} 条成功，{failed} 条失败", file=sys.stdout)
                    except Exception as save_error:
                        tqdm.write(f"[警告] 保存失败: {str(save_error)[:100]}", file=sys.stdout)
                else:
                    failed += 1
                
                # 更新进度条后置信息
                pbar.set_postfix({
                    '成功': processed, 
                    '失败': failed, 
                    '跳过': skipped
                })
                
                # 延迟以避免API速率限制
                if delay > 0:
                    time.sleep(delay)
        
        finally:
            pbar.close()
            # 确保最终保存（即使出现异常也保存，按ID数字顺序排序）
            try:
                self.data_loader.save_json(results, output_file, sort_keys=True)
            except Exception as e:
                print(f"\n[警告] 最终保存时出错: {str(e)}", flush=True)
        
        # 最终确认保存（数据已在实时保存，这里只是确认，按ID数字顺序排序）
        print(f"\n[完成] 正在确认最终保存...", flush=True)
        try:
            self.data_loader.save_json(results, output_file, sort_keys=True)
            print(f"[完成] ✓ 最终保存确认完成", flush=True)
        except Exception as e:
            print(f"[警告] 最终保存确认失败: {str(e)}", flush=True)
        
        print(f"\n{'='*60}", flush=True)
        print(f"[完成] 处理完成！", flush=True)
        print(f"[统计] 成功: {processed} 条", flush=True)
        print(f"[统计] 失败: {failed} 条", flush=True)
        print(f"[统计] 跳过: {skipped} 条", flush=True)
        print(f"[统计] 总计: {len(results)} 条", flush=True)
        print(f"[保存] 结果已实时保存到: {output_file}", flush=True)
        print(f"{'='*60}", flush=True)

