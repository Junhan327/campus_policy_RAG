"""BM25 关键词检索：零依赖的中文友好实现。"""

import math
import re
from collections import Counter
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字按整词，中文按单字 + 相邻二元组（不依赖 jieba）。"""
    tokens: list[str] = []
    for chunk in _TOKEN_RE.findall(text.lower()):
        if chunk[0].isascii():
            tokens.append(chunk)
        else:
            tokens.extend(chunk)
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


class BM25:
    """Okapi BM25 打分器。

    用法：
        index = BM25.from_texts(["研究生宿舍申请需提前提交申请表。"])
        index.search(tokenize("宿舍申请"), top_k=3)  # [(文档下标, 得分), ...]
    """

    def __init__(
        self,
        docs: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """
        :param docs: 分词后的文档列表，每个文档是一个包含词汇的列表
        :param k1: 词频饱和参数
        :param b: 文档长度归一化参数
        """
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in docs]
        self.avgdl = sum(self.doc_len) / len(docs) if docs else 0.0
        self.doc_freqs = [Counter(doc) for doc in docs]
        self.idf = self._compute_idf()

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25":
        """由原始文本列表直接构建索引（内部调用 tokenize）。"""
        return cls([tokenize(text) for text in texts], k1=k1, b=b)

    def _compute_idf(self) -> dict[str, float]:
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        n = len(self.docs)
        return {
            word: math.log((n - freq + 0.5) / (freq + 0.5) + 1)
            for word, freq in df.items()
        }

    def score(self, doc_idx: int, query: Sequence[str]) -> float:
        """计算第 doc_idx 篇文档与查询词列表的 BM25 得分。"""
        if not self.avgdl:
            return 0.0
        freqs = self.doc_freqs[doc_idx]
        score = 0.0
        for word in query:
            freq = freqs.get(word, 0)
            if not freq:
                continue
            score += (
                self.idf.get(word, 0.0)
                * freq
                * (self.k1 + 1)
                / (
                    freq
                    + self.k1 * (1 - self.b + self.b * self.doc_len[doc_idx] / self.avgdl)
                )
            )
        return score

    def get_scores(self, query: Sequence[str]) -> list[float]:
        """返回所有文档与查询的得分。"""
        return [self.score(i, query) for i in range(len(self.docs))]

    def search(
        self, query: Sequence[str], top_k: int = 5
    ) -> list[tuple[int, float]]:
        """返回得分最高的 (文档下标, 得分)，没有词命中的文档不计入。"""
        scored = [
            (idx, score)
            for idx, score in enumerate(self.get_scores(query))
            if score > 0
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]