from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "参考文献原文"
INDEX_PATH = ROOT / "参考文献下载清单.csv"


def slugify(text: str) -> str:
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120]


REFERENCES = [
    {"id": 1, "title": "Thinking Preference Optimization", "url": "https://arxiv.org/pdf/2502.13173.pdf", "kind": "pdf"},
    {"id": 2, "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "url": "https://arxiv.org/pdf/2201.11903.pdf", "kind": "pdf"},
    {"id": 3, "title": "Self-Consistency Improves Chain of Thought Reasoning in Language Models", "url": "https://arxiv.org/pdf/2203.11171.pdf", "kind": "pdf"},
    {"id": 4, "title": "STaR Self-Taught Reasoner Bootstrapping Reasoning With Reasoning", "url": "https://arxiv.org/pdf/2203.14465.pdf", "kind": "pdf"},
    {"id": 5, "title": "ReAct Synergizing Reasoning and Acting in Language Models", "url": "https://arxiv.org/pdf/2210.03629.pdf", "kind": "pdf"},
    {"id": 6, "title": "Training Language Models to Follow Instructions with Human Feedback", "url": "https://arxiv.org/pdf/2203.02155.pdf", "kind": "pdf"},
    {"id": 7, "title": "Direct Preference Optimization Your Language Model Is Secretly a Reward Model", "url": "https://arxiv.org/pdf/2305.18290.pdf", "kind": "pdf"},
    {"id": 8, "title": "LoRA Low-Rank Adaptation of Large Language Models", "url": "https://arxiv.org/pdf/2106.09685.pdf", "kind": "pdf"},
    {"id": 9, "title": "QLoRA Efficient Finetuning of Quantized LLMs", "url": "https://arxiv.org/pdf/2305.14314.pdf", "kind": "pdf"},
    {"id": 10, "title": "Qwen2 Technical Report", "url": "https://arxiv.org/pdf/2407.10671.pdf", "kind": "pdf"},
    {"id": 11, "title": "Constitutional AI Harmlessness From AI Feedback", "url": "https://arxiv.org/pdf/2212.08073.pdf", "kind": "pdf"},
    {"id": 12, "title": "Llama 2 Open Foundation and Fine-Tuned Chat Models", "url": "https://arxiv.org/pdf/2307.09288.pdf", "kind": "pdf"},
    {"id": 13, "title": "PaLM Scaling Language Modeling with Pathways", "url": "https://arxiv.org/pdf/2204.02311.pdf", "kind": "pdf"},
    {"id": 14, "title": "Language Models Are Few-Shot Learners", "url": "https://arxiv.org/pdf/2005.14165.pdf", "kind": "pdf"},
    {"id": 15, "title": "Attention Is All You Need", "url": "https://arxiv.org/pdf/1706.03762.pdf", "kind": "pdf"},
    {"id": 16, "title": "BERT Pre-Training of Deep Bidirectional Transformers for Language Understanding", "url": "https://aclanthology.org/N19-1423.pdf", "kind": "pdf"},
    {"id": 17, "title": "BPR Bayesian Personalized Ranking From Implicit Feedback", "url": "https://auai.org/uai2009/papers/UAI2009_0139_48141db02b9f0b02bc7158819ebfa2c7.pdf", "kind": "pdf"},
    {"id": 18, "title": "Matrix Factorization Techniques for Recommender Systems", "url": "https://www.chrisvolinsky.com/publications/17545-matrix-factorization-techniques-for-recommender-systems", "kind": "html"},
    {"id": 19, "title": "Neural Collaborative Filtering", "url": "https://arxiv.org/pdf/1708.05031.pdf", "kind": "pdf"},
    {"id": 20, "title": "Wide and Deep Learning for Recommender Systems", "url": "https://arxiv.org/pdf/1606.07792.pdf", "kind": "pdf"},
    {"id": 21, "title": "Deep Neural Networks for YouTube Recommendations", "url": "https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf", "kind": "pdf"},
    {"id": 22, "title": "Session-Based Recommendations with Recurrent Neural Networks", "url": "https://arxiv.org/pdf/1511.06939.pdf", "kind": "pdf"},
    {"id": 23, "title": "Deep Interest Network for Click-Through Rate Prediction", "url": "https://arxiv.org/pdf/1706.06978.pdf", "kind": "pdf"},
    {"id": 24, "title": "Deep Interest Evolution Network for Click-Through Rate Prediction", "url": "https://ojs.aaai.org/index.php/AAAI/article/download/4545/4423", "kind": "pdf"},
    {"id": 25, "title": "Self-Attentive Sequential Recommendation", "url": "https://cseweb.ucsd.edu/~jmcauley/pdfs/icdm18.pdf", "kind": "pdf"},
    {"id": 26, "title": "BERT4Rec Sequential Recommendation with Bidirectional Encoder Representations from Transformer", "url": "https://arxiv.org/pdf/1904.06690.pdf", "kind": "pdf"},
    {"id": 27, "title": "Neural Graph Collaborative Filtering", "url": "https://arxiv.org/pdf/1905.08108.pdf", "kind": "pdf"},
    {"id": 28, "title": "LightGCN Simplifying and Powering Graph Convolution Network for Recommendation", "url": "https://arxiv.org/pdf/2002.02126.pdf", "kind": "pdf"},
    {"id": 29, "title": "DeepFM A Factorization-Machine Based Neural Network for CTR Prediction", "url": "https://www.ijcai.org/proceedings/2017/0239.pdf", "kind": "pdf"},
    {"id": 30, "title": "Deep and Cross Network for Ad Click Predictions", "url": "https://arxiv.org/pdf/1708.05123.pdf", "kind": "pdf"},
    {"id": 31, "title": "xDeepFM Combining Explicit and Implicit Feature Interactions for Recommender Systems", "url": "https://arxiv.org/pdf/1803.05170.pdf", "kind": "pdf"},
    {"id": 32, "title": "Attentional Factorization Machines Learning the Weight of Feature Interactions via Attention Networks", "url": "https://www.ijcai.org/proceedings/2017/0435.pdf", "kind": "pdf"},
    {"id": 33, "title": "Inferring Networks of Substitutable and Complementary Products", "url": "https://cir.nii.ac.jp/crid/1360011145903040512", "kind": "html"},
    {"id": 34, "title": "Deep Learning Based Recommender System A Survey and New Perspectives", "url": "https://arxiv.org/pdf/1707.07435.pdf", "kind": "pdf"},
    {"id": 35, "title": "The MovieLens Datasets History and Context", "url": "https://experts.umn.edu/en/publications/the-movielens-datasets-history-and-context/", "kind": "html"},
    {"id": 36, "title": "Self-Refine Iterative Refinement with Self-Feedback", "url": "https://arxiv.org/pdf/2303.17651.pdf", "kind": "pdf"},
    {"id": 37, "title": "Reflexion Language Agents with Verbal Reinforcement Learning", "url": "https://arxiv.org/pdf/2303.11366.pdf", "kind": "pdf"},
    {"id": 38, "title": "Finetuned Language Models Are Zero-Shot Learners", "url": "https://arxiv.org/pdf/2109.01652.pdf", "kind": "pdf"},
    {"id": 39, "title": "考虑知识特征的序列推荐方法综述", "url": "http://manu44.magtech.com.cn/Jwk_infotech_wk3/CN/Y2025/V9/I5/1", "kind": "html"},
    {"id": 40, "title": "基于知识图谱的推荐系统研究综述", "url": "http://manu44.magtech.com.cn/Jwk_infotech_wk3/CN/Y2021/V5/I12/1", "kind": "html"},
    {"id": 41, "title": "可解释推荐模型中的可解释性方法研究综述", "url": "https://manu44.magtech.com.cn/Jwk_infotech_wk3/CN/10.11925/infotech.2096-3467.2023.0691", "kind": "html"},
    {"id": 42, "title": "学者研究兴趣识别综述", "url": "http://manu44.magtech.com.cn/Jwk_infotech_wk3/CN/Y2022/V6/I4/16", "kind": "html"},
    {"id": 43, "title": "基于大语言模型的问答技术研究进展综述", "url": "http://manu44.magtech.com.cn/Jwk_infotech_wk3/CN/Y2024/V8/I6/16", "kind": "html"},
]


def iter_rows() -> Iterable[dict]:
    for ref in REFERENCES:
        suffix = ".pdf" if ref["kind"] == "pdf" else ".html"
        filename = f"[{ref['id']:02d}] {slugify(ref['title'])}{suffix}"
        out_path = OUT_DIR / filename
        status = "ok"
        detail = ""
        try:
            req = Request(
                ref["url"],
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                },
            )
            with urlopen(req, timeout=60) as resp:
                content = resp.read()
            if ref["kind"] == "pdf" and b"%PDF" not in content[:1024]:
                status = "warning"
                detail = "response is not a standard PDF header"
            out_path.write_bytes(content)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            status = "failed"
            detail = str(exc)
        yield {
            "id": ref["id"],
            "title": ref["title"],
            "url": ref["url"],
            "kind": ref["kind"],
            "file": str(out_path.name),
            "status": status,
            "detail": detail,
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(iter_rows())
    with INDEX_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "title", "url", "kind", "file", "status", "detail"],
        )
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(1 for row in rows if row["status"] == "ok")
    warning = sum(1 for row in rows if row["status"] == "warning")
    failed = sum(1 for row in rows if row["status"] == "failed")
    print(f"done: ok={ok}, warning={warning}, failed={failed}")


if __name__ == "__main__":
    main()
