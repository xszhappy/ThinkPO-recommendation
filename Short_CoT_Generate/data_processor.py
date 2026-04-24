"""
数据处理模块（Short CoT）
"""
import sys
import time
import re
from typing import Dict, Any, Optional
from tqdm import tqdm

from .api_client import OllamaAPIClient
from .prompt_builder import PromptBuilder
from .data_loader import DataLoader
from .config import Config


class DataProcessor:
    """数据处理器"""

    def __init__(self, api_client: OllamaAPIClient, prompt_builder: PromptBuilder):
        self.api_client = api_client
        self.prompt_builder = prompt_builder
        self.data_loader = DataLoader()

    @staticmethod
    def _normalize_text(text: str) -> str:
        """标准化文本：HTML 实体、转义字符、空白、大小写，便于模糊匹配"""
        if text is None:
            return ""
        import html, codecs, re
        normalized = html.unescape(str(text))
        # 处理转义的引号、unicode 等（例如 \" -> "）
        try:
            normalized = codecs.decode(normalized, "unicode_escape")
        except Exception:
            pass
        # 去除反斜杠类转义符的影响
        normalized = normalized.replace("\\\"", "\"").replace("\\'", "'").replace("\\\\", "\\")
        normalized = normalized.replace("\\", "")
        normalized = normalized.replace("\u00a0", " ")
        # 去掉多余标点（保留字母数字空格）
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        # 折叠重复空白
        normalized = " ".join(normalized.split())
        return normalized.strip().lower()

    def _find_best_candidate(self, target_norm: str, candidates: Dict[str, str]) -> Optional[str]:
        """从候选中找到与规范化目标最接近的名称（宽松模糊匹配）"""
        if not target_norm:
            return None
        from difflib import SequenceMatcher
        best = None
        best_score = 0.0
        for cand in candidates.values():
            c_norm = self._normalize_text(cand)
            if not c_norm:
                continue
            if target_norm == c_norm:
                return cand
            # 包含关系打分（宽松：候选被包含或决策被包含均可）
            if c_norm in target_norm or target_norm in c_norm:
                score = max(len(c_norm), len(target_norm)) / max(len(target_norm), len(c_norm))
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
        history = item.get("history", [])
        candidates = item.get("candidates", {})

        prompt = self.prompt_builder.build(history, candidates)
        try:
            result = self.api_client.generate_with_retry(
                prompt,
                max_retries=max_retries or Config.MAX_RETRIES,
                delay=delay or Config.API_DELAY,
                verbose=verbose,
                idx=idx,
                show_stream=Config.SHOW_STREAM_DEBUG if verbose else False,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE,
                timeout=Config.API_TIMEOUT,
            )
            if result:
                if "short_cot_reasoning" not in result:
                    result["short_cot_reasoning"] = {}

                reasoning_data = result.get("short_cot_reasoning", {})
                step4_text = ""
                if isinstance(reasoning_data, dict):
                    step4_text = reasoning_data.get("4", "")
                elif isinstance(reasoning_data, str):
                    reasoning_steps = self._split_reasoning_into_steps(reasoning_data)
                    step4_text = reasoning_steps.get("4", "")

                extracted = None
                if step4_text:
                    extracted = self._extract_recommendation_from_step4(step4_text, candidates)

                if extracted:
                    result["recommendation_decision"] = extracted
                    if verbose and idx is not None:
                        tqdm.write(f"[索引 {idx}] ✓ 从步骤3中提取推荐: {extracted[:50]}...", file=sys.stdout)
                else:
                    ai_rec = result.get("recommendation_decision", "")
                    if ai_rec and self._validate_recommendation(ai_rec, candidates):
                        result["recommendation_decision"] = ai_rec
                    else:
                        corrected = self._correct_recommendation(ai_rec, candidates) if ai_rec else None
                        result["recommendation_decision"] = corrected or ""
                        if verbose and idx is not None and not corrected:
                            tqdm.write(f"[索引 {idx}] ⚠ 无法提取有效推荐", file=sys.stdout)

                if verbose and idx is not None:
                    reasoning_len = len(str(reasoning_data))
                    decision_len = len(result.get("recommendation_decision", ""))
                    tqdm.write(f"[索引 {idx}] ✓ 完成 (推理: {reasoning_len} 字符, 决策: {decision_len} 字符)", file=sys.stdout)
            return result
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if verbose and idx is not None:
                tqdm.write(f"[索引 {idx}] ✗ 生成失败: {str(e)[:200]}", file=sys.stdout)
            return None

    def _extract_recommendation_from_step4(self, step_text: str, candidates: Dict[str, str]) -> Optional[str]:
        step_text_norm = self._normalize_text(step_text)
        if not step_text_norm or not candidates:
            return None
        step_lower = step_text_norm

        for name in sorted(candidates.values(), key=len, reverse=True):
            norm = self._normalize_text(name)
            if norm and norm in step_lower:
                return name

        patterns = [
            r'["\']([^"\']+)["\']',
            r'item\s+["\']([^"\']+)["\']',
            r'candidate\s+["\']([^"\']+)["\']',
        ]
        for p in patterns:
            matches = re.findall(p, step_text, re.IGNORECASE)
            for m in matches:
                m_norm = self._normalize_text(m)
                best = self._find_best_candidate(m_norm, candidates)
                if best:
                    return best

        rec_patterns = [
            r'(?:recommend|suggest|choose|select)[\s:]+([^\.\n]+)',
            r'recommendation[:\s]+([^\.\n]+)',
            r'item\s+\d+[:\s]+([^\.\n]+)',
        ]
        for p in rec_patterns:
            matches = re.findall(p, step_text, re.IGNORECASE)
            for m in matches:
                m_norm = self._normalize_text(re.sub(r'^["\']|["\']$', '', m.strip()))
                best = self._find_best_candidate(m_norm, candidates)
                if best:
                    return best

        return self._find_best_candidate(step_text_norm, candidates)

    def _validate_recommendation(self, recommendation: str, candidates: Dict[str, str]) -> bool:
        if not recommendation:
            return False
        rec_norm = self._normalize_text(recommendation)
        for cand in candidates.values():
            if rec_norm == self._normalize_text(cand):
                return True
        if ":" in rec_norm:
            parts = rec_norm.split(":", 1)
            if len(parts) == 2:
                name = self._normalize_text(parts[1])
                for cand in candidates.values():
                    if name == self._normalize_text(cand):
                        return True
        for cand in candidates.values():
            c_norm = self._normalize_text(cand)
            if len(c_norm) > 20 and c_norm in rec_norm:
                idx = rec_norm.find(c_norm)
                before = rec_norm[:idx].strip()
                after = rec_norm[idx + len(c_norm):].strip()
                if (not before or before.endswith(":")) and (not after or after.startswith((".", ",", " "))):
                    return True
        return False

    def _correct_recommendation(self, recommendation: str, candidates: Dict[str, str]) -> Optional[str]:
        if not recommendation:
            return None
        rec_norm = self._normalize_text(recommendation)

        if ":" in rec_norm:
            parts = rec_norm.split(":", 1)
            if len(parts) == 2:
                name = self._normalize_text(parts[1])
                for cand in candidates.values():
                    if name == self._normalize_text(cand):
                        return cand

        direct = self._find_best_candidate(rec_norm, candidates)
        return direct

    def _split_reasoning_into_steps(self, reasoning_text: str) -> Dict[str, str]:
        if not reasoning_text:
            return {}
        steps = {}
        matches = re.findall(r'Step\s+(\d+)[:：]\s*([^S]*(?=Step\s+\d+[:：]|$))', reasoning_text, re.DOTALL | re.IGNORECASE)
        if matches and len(matches) >= 2:
            for num, content in matches:
                content = re.sub(r'^(User Profile Understanding|Item Feature Analysis|Matching Logic Reasoning|Recommendation Decision)[:：]?\s*', '', content.strip(), flags=re.IGNORECASE)
                if content:
                    steps[num] = content
        else:
            names = [("1", "User Profile Understanding"), ("2", "Item Feature Analysis"), ("3", "Matching Logic Reasoning"), ("4", "Recommendation Decision")]
            positions = []
            for num, name in names:
                patterns = [
                    rf'Step\s+{num}[:：]\s*{re.escape(name)}[:：]?\s*',
                    rf'{re.escape(name)}[:：]?\s*',
                    rf'Step\s+{num}[:：]\s*',
                ]
                for p in patterns:
                    m = re.search(p, reasoning_text, re.IGNORECASE)
                    if m:
                        positions.append((num, name, m.start(), m.end()))
                        break
            positions.sort(key=lambda x: x[2])
            for i, (num, name, s, e) in enumerate(positions):
                end_pos = positions[i + 1][2] if i + 1 < len(positions) else len(reasoning_text)
                content = reasoning_text[e:end_pos].strip()
                if content:
                    steps[num] = content
        if not steps:
            steps["1"] = reasoning_text.strip()
        return steps

    def process_dataset(self, input_file: str, output_file: str,
                       start_idx: int = 0, end_idx: Optional[int] = None,
                       delay: Optional[float] = None, max_retries: Optional[int] = None,
                       save_interval: Optional[int] = None):
        delay = delay or Config.API_DELAY
        max_retries = max_retries or Config.MAX_RETRIES
        save_interval = save_interval or Config.SAVE_INTERVAL

        print(f"[初始化] 正在读取数据文件: {input_file}", flush=True)
        input_data = self.data_loader.load_json(input_file)
        total_items = len(input_data)
        if end_idx is None:
            end_idx = total_items
        print(f"[初始化] 总共 {total_items} 条数据，将处理索引 {start_idx} 到 {end_idx-1}", flush=True)

        results = self.data_loader.load_or_create_json(output_file)
        if results:
            print(f"[初始化] 发现已有输出文件，已加载 {len(results)} 条结果", flush=True)

        processed = 0
        failed = 0
        skipped = 0
        first_save = True

        pbar = tqdm(range(start_idx, min(end_idx, total_items)),
                    desc="生成短CoT数据",
                    unit="条", ncols=120, file=sys.stdout, dynamic_ncols=True)
        try:
            for idx in pbar:
                key = str(idx)
                if key in results:
                    skipped += 1
                    pbar.set_postfix({"成功": processed, "失败": failed, "跳过": skipped})
                    continue

                item = input_data[key]
                pbar.set_description(f"处理索引 {idx}")
                ai_result = self.process_single_item(
                    item,
                    max_retries=max_retries,
                    delay=delay,
                    idx=idx,
                    verbose=True
                )

                if ai_result:
                    result_item = {}
                    if "history" in item:
                        result_item["history"] = item["history"]
                    if "candidates" in item:
                        result_item["candidates"] = item["candidates"]
                    if "answer" in item:
                        result_item["answer"] = item["answer"]

                    reasoning_data = ai_result.get("short_cot_reasoning", "")
                    if isinstance(reasoning_data, dict):
                        result_item["short_cot_reasoning"] = reasoning_data
                    elif isinstance(reasoning_data, str):
                        result_item["short_cot_reasoning"] = self._split_reasoning_into_steps(reasoning_data)
                    else:
                        result_item["short_cot_reasoning"] = {}

                    result_item["recommendation_decision"] = ai_result.get("recommendation_decision", "")

                    results[key] = result_item
                    processed += 1

                    try:
                        self.data_loader.save_json(results, output_file)
                        if first_save:
                            tqdm.write(f"[保存] 开始实时保存到: {output_file}", file=sys.stdout)
                            first_save = False
                        if processed % save_interval == 0:
                            tqdm.write(f"[保存] 已实时保存 {processed} 条成功，{failed} 条失败", file=sys.stdout)
                    except Exception as save_error:
                        tqdm.write(f"[警告] 保存失败: {str(save_error)[:100]}", file=sys.stdout)
                else:
                    failed += 1

                pbar.set_postfix({"成功": processed, "失败": failed, "跳过": skipped})
                if delay > 0:
                    time.sleep(delay)
        finally:
            pbar.close()
            try:
                self.data_loader.save_json(results, output_file)
            except Exception as e:
                print(f"\n[警告] 最终保存时出错: {str(e)}", flush=True)

        print(f"\n[完成] 正在确认最终保存...", flush=True)
        try:
            self.data_loader.save_json(results, output_file)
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

