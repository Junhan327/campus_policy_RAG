"""BM25 打分器单元测试。"""

from app.services.bm25 import BM25, tokenize


def test_tokenize_handles_chinese_and_english():
    tokens = tokenize("RAG 检索 Test_1")

    assert "rag" in tokens
    assert "test_1" in tokens
    assert "检" in tokens and "索" in tokens
    assert "检索" in tokens


def test_search_ranks_keyword_match_first():
    index = BM25.from_texts(
        [
            "奖学金评定每学年一次。",
            "研究生宿舍申请需在开学前两周提交申请表。",
            "校园卡补办需携带学生证。",
        ]
    )

    hits = index.search(tokenize("宿舍怎么申请"), top_k=1)

    assert hits and hits[0][0] == 1
    assert hits[0][1] > 0


def test_empty_corpus_and_empty_query_are_safe():
    assert BM25.from_texts([]).search(tokenize("宿舍申请")) == []
    index = BM25.from_texts(["校园卡补办需携带学生证。"])
    assert index.search([], top_k=3) == []
