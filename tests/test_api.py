from fastapi.testclient import TestClient

from papertrail.api import main
from papertrail.generation.answer import analyze_answer
from papertrail.retrieval.vector_search import RetrievedChunk

client = TestClient(main.app)  # no 'with', so the startup warm-up is skipped


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_ask_returns_answer_and_sources(monkeypatch):
    chunk = RetrievedChunk(1, "2610.00001", "A Title", "Method", 3, "some chunk text", 0.5)
    monkeypatch.setattr(
        main, "answer_question",
        lambda q, k, retriever: analyze_answer(q, "It works [1].", [chunk]),
    )
    r = client.post("/ask", json={"question": "Does it work?"})
    body = r.json()
    assert r.status_code == 200
    assert body["verified"] and body["cited"] == [1]
    assert body["sources"][0]["arxiv_id"] == "2610.00001"


def test_unknown_retriever_is_rejected():
    r = client.post("/ask", json={"question": "anything", "retriever": "nope"})
    assert r.status_code == 422


def test_index_serves_page_with_headline_numbers():
    r = client.get("/")
    assert r.status_code == 200
    assert main.HEADLINE["recall_at_5"] in r.text


def test_ask_exposes_retrieval_trace(monkeypatch):
    chunk = RetrievedChunk(
        1, "2610.00001", "A Title", "Method", 3, "LoRA weights are merged", 2.5,
        vector_rank=4, vector_score=0.81, keyword_rank=None, keyword_score=None, rrf_score=0.016,
    )
    monkeypatch.setattr(
        main, "answer_question",
        lambda q, k, retriever: analyze_answer(q, "They are merged [1].", [chunk]),
    )
    body = client.post("/ask", json={"question": "What happens to LoRA weights?"}).json()
    src = body["sources"][0]
    assert body["retriever"] == "hybrid_rerank"
    assert src["score_kind"] == "rerank"
    assert src["vector_rank"] == 4 and src["keyword_rank"] is None
    assert src["matched_terms"] == ["lora", "weights"]


def test_rate_limit_returns_429(monkeypatch):
    chunk = RetrievedChunk(1, "2610.00001", "A Title", None, 0, "text", 0.5)
    monkeypatch.setattr(
        main, "answer_question",
        lambda q, k, retriever: analyze_answer(q, "Yes [1].", [chunk]),
    )
    main.limiter.reset()
    codes = [client.post("/ask", json={"question": "Does it work?"}).status_code for _ in range(11)]
    main.limiter.reset()
    assert codes[:10] == [200] * 10 and codes[10] == 429


def test_health_reports_database_down(monkeypatch):
    def boom(*a, **kw):
        raise main.psycopg.OperationalError("no db")

    monkeypatch.setattr(main.psycopg, "connect", boom)
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "down"
