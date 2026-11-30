from papertrail.retrieval.hybrid import rrf_fuse
from papertrail.retrieval.keyword_search import build_tsquery
from papertrail.retrieval.vector_search import RetrievedChunk


def _c(i: int) -> RetrievedChunk:
    return RetrievedChunk(i, "p", "t", None, i, "x", 0.0)


def test_rrf_prefers_chunks_found_by_both_retrievers():
    fused = rrf_fuse([[_c(1), _c(2), _c(3)], [_c(3), _c(1), _c(4)]])
    assert [c.chunk_id for c in fused][:2] == [1, 3]
    assert {c.chunk_id for c in fused} == {1, 2, 3, 4}


def test_rrf_scores_descend():
    fused = rrf_fuse([[_c(1), _c(2)], [_c(2), _c(3)]])
    scores = [c.score for c in fused]
    assert scores == sorted(scores, reverse=True)


def test_build_tsquery_drops_stopwords_and_dedupes():
    assert (
        build_tsquery("What is retrieval-augmented generation?")
        == "retrieval | augmented | generation"
    )
    assert build_tsquery("RAG rag RAG") == "rag"
    assert build_tsquery("what is the") == ""


def test_hybrid_search_attaches_per_stage_trace(monkeypatch):
    from dataclasses import replace

    from papertrail.retrieval import hybrid

    vec = [replace(_c(1), score=0.9), replace(_c(2), score=0.8)]
    kw = [replace(_c(2), score=0.5), replace(_c(3), score=0.4)]
    monkeypatch.setattr(hybrid, "vector_search", lambda q, k, conn: vec)
    monkeypatch.setattr(hybrid, "keyword_search", lambda q, k, conn: kw)

    class _Conn:
        def execute(self, *a):
            return None

    out = {c.chunk_id: c for c in hybrid.hybrid_search("q", k=3, conn=_Conn())}
    assert out[2].vector_rank == 2 and out[2].keyword_rank == 1
    assert out[2].vector_score == 0.8 and out[2].keyword_score == 0.5
    assert out[1].keyword_rank is None and out[3].vector_rank is None
    assert out[2].rrf_score == out[2].score
