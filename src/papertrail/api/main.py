"""FastAPI app.  Run:  uvicorn papertrail.api.main:app --reload"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from papertrail.config import get_settings
from papertrail.generation.answer import answer_question
from papertrail.generation.llm import GuardrailExceeded
from papertrail.generation.faithfulness import score_answer
from papertrail.retrieval.keyword_search import build_tsquery
from papertrail.retrieval.registry import DEFAULT_RETRIEVER, RETRIEVERS

# Initialize limiter at module level (key_func uses client IP)
limiter = Limiter(key_func=get_remote_address)

templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")

# Headline numbers for the banner, from the frozen eval (see README). Kept as a
# constant because evaluation/ is not shipped in the Docker image.
HEADLINE = {
    "recall_at_5": "87.1%",
    "recall_baseline": "68.6%",
    "mrr_at_10": "0.812",
    "faithfulness": "96.6%",
    "eval_questions": 70,
}

# What `score` means for each retriever, so the UI labels it correctly.
SCORE_KIND = {
    "vector": "cosine",
    "keyword": "ts_rank",
    "hybrid": "rrf",
    "hybrid_rerank": "rerank",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:  # load the embedding model once at startup
        RETRIEVERS[DEFAULT_RETRIEVER]("warm up", k=1)
    except Exception:  # noqa: BLE001 - the API should still start if the DB is down
        pass
    # Attach limiter to app state for potential middleware use
    app.state.limiter = limiter
    yield


app = FastAPI(title="PaperTrail", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter
# Without this, slowapi's RateLimitExceeded surfaces as a 500 instead of a 429.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=get_settings().max_question_length)
    k: int = Field(5, ge=1, le=10)
    retriever: str = DEFAULT_RETRIEVER
    verify: bool = False  # also run the LLM faithfulness judge (slower)


class SourceOut(BaseModel):
    n: int
    arxiv_id: str
    title: str
    section: str | None
    chunk_index: int
    score: float
    score_kind: str  # cosine | ts_rank | rrf | rerank
    vector_rank: int | None = None
    vector_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    matched_terms: list[str] = []  # query terms that appear in the chunk text
    snippet: str


class AskResponse(BaseModel):
    answer: str
    retriever: str
    abstained: bool
    verified: bool  # every sentence cites a real source
    cited: list[int]
    invalid_citations: list[int]
    uncited_sentences: list[str]
    sentence_faithfulness: list[dict] | None = None  # per-sentence is_cited/is_supported flags
    faithfulness: float | None = None  # only when verify=true; aggregate of supported/cited
    sources: list[SourceOut]


@app.get("/health")
def health() -> dict:
    """API liveness plus a quick database ping, used by the page's status dot."""
    try:
        # 10s, not 2s: a cold Neon compute plus TLS to a remote region can take several seconds.
        with psycopg.connect(get_settings().database_url, connect_timeout=10) as conn:
            conn.execute("SELECT 1")
        database = "ok"
    except psycopg.Error:
        database = "down"
    return {"status": "ok", "database": database, "default_retriever": DEFAULT_RETRIEVER}


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Serve the main frontend page."""
    return templates.TemplateResponse(
        request,
        "index.html",
        {"headline": HEADLINE, "max_question_length": get_settings().max_question_length},
    )


def matched_terms(question: str, content: str) -> list[str]:
    """Query terms (as used by keyword search) that appear in the chunk.

    Plain word match, so it approximates Postgres stemming rather than reproducing it.
    """
    words = set(re.findall(r"[a-z0-9]+", content.lower()))
    terms = [t for t in build_tsquery(question).split(" | ") if t]
    return [t for t in terms if t in words]


@app.post("/ask", response_model=AskResponse)
@limiter.limit("10/minute")
def ask(req: AskRequest, request: Request) -> AskResponse:
    if req.retriever not in RETRIEVERS:
        raise HTTPException(422, f"retriever must be one of {sorted(RETRIEVERS)}")
    try:
        result = answer_question(req.question, k=req.k, retriever=req.retriever)
        if req.verify:
            faithfulness_data = score_answer(result, judge_model=get_settings().judge_model or None)
            faithfulness = faithfulness_data["faithfulness"]
            sentence_faithfulness = faithfulness_data.get("sentence_faithfulness", [])
        else:
            faithfulness = None
            sentence_faithfulness = None  # not computed when verify=false
    except psycopg.OperationalError as exc:
        raise HTTPException(503, f"database unavailable: {exc}") from exc
    except GuardrailExceeded as exc:
        raise HTTPException(429, str(exc)) from exc
    except (httpx.HTTPError, RuntimeError) as exc:
        raise HTTPException(502, f"LLM request failed: {exc}") from exc
    return AskResponse(
        answer=result.text,
        retriever=req.retriever,
        abstained=result.abstained,
        verified=result.verified,
        cited=result.cited,
        invalid_citations=result.invalid_citations,
        uncited_sentences=result.uncited_sentences,
        sentence_faithfulness=sentence_faithfulness,
        faithfulness=faithfulness,
        sources=[
            SourceOut(
                n=i, arxiv_id=c.arxiv_id, title=c.title, section=c.section,
                chunk_index=c.chunk_index, score=c.score,
                score_kind=SCORE_KIND.get(req.retriever, "score"),
                vector_rank=c.vector_rank, vector_score=c.vector_score,
                keyword_rank=c.keyword_rank, keyword_score=c.keyword_score,
                rrf_score=c.rrf_score,
                matched_terms=matched_terms(req.question, c.content),
                snippet=c.content[:300],
            )
            for i, c in enumerate(result.sources, 1)
        ],
    )