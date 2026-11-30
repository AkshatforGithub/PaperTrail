"""Hybrid retrieval: vector + keyword results merged with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import replace

import psycopg

from papertrail.config import get_settings
from papertrail.retrieval.keyword_search import keyword_search
from papertrail.retrieval.rerank import rerank
from papertrail.retrieval.vector_search import RetrievedChunk, vector_search

RRF_K = 60  # standard RRF constant
CANDIDATES = 50  # results taken from each retriever before fusing
RERANK_POOL = 30  # fused results handed to the cross-encoder


def rrf_fuse(
    rankings: list[list[RetrievedChunk]], k_rrf: int = RRF_K
) -> list[RetrievedChunk]:
    """score(chunk) = sum over rankings of 1 / (k_rrf + rank)."""
    scores: dict[int, float] = {}
    first_seen: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                k_rrf + rank
            )
            first_seen.setdefault(chunk.chunk_id, chunk)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [replace(first_seen[cid], score=scores[cid]) for cid in ordered]


def hybrid_search(
    question: str,
    k: int | None = None,
    conn: psycopg.Connection | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    k = settings.top_k if k is None else k
    if k < 1:
        raise ValueError("k must be >= 1")
    own_conn = conn is None
    if own_conn:
        conn = psycopg.connect(settings.database_url)
    try:
        conn.execute("SET hnsw.ef_search = 200")  # default 40 would cap results at 40
        vec = vector_search(question, k=CANDIDATES, conn=conn)
        kw = keyword_search(question, k=CANDIDATES, conn=conn)
    finally:
        if own_conn:
            conn.close()
    vec_ranks = _ranks(vec)
    kw_ranks = _ranks(kw)
    return [_with_trace(c, vec_ranks, kw_ranks) for c in rrf_fuse([vec, kw])[:k]]


def _ranks(ranking: list[RetrievedChunk]) -> dict[int, tuple[int, float]]:
    return {c.chunk_id: (rank, c.score) for rank, c in enumerate(ranking, 1)}


def _with_trace(
    chunk: RetrievedChunk,
    vec_ranks: dict[int, tuple[int, float]],
    kw_ranks: dict[int, tuple[int, float]],
) -> RetrievedChunk:
    """Attach each retriever's rank and score to a fused chunk. Ranking is unchanged."""
    v = vec_ranks.get(chunk.chunk_id)
    w = kw_ranks.get(chunk.chunk_id)
    return replace(
        chunk,
        vector_rank=v[0] if v else None,
        vector_score=v[1] if v else None,
        keyword_rank=w[0] if w else None,
        keyword_score=w[1] if w else None,
        rrf_score=chunk.score,
    )


def hybrid_rerank_search(
    question: str,
    k: int | None = None,
    conn: psycopg.Connection | None = None,
) -> list[RetrievedChunk]:
    k = get_settings().top_k if k is None else k
    pool = hybrid_search(question, k=max(RERANK_POOL, k), conn=conn)
    return rerank(question, pool, k)
