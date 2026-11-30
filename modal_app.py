"""Deploy the PaperTrail API on Modal.

    modal deploy modal_app.py

Secrets come from the Modal secret "papertrail-secrets" (DATABASE_URL for Neon,
GROQ_API_KEY, LLM_MODEL, JUDGE_MODEL, ...). It is created from .env; see README.
"""

from __future__ import annotations

import modal

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libpq5")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_pyproject("pyproject.toml")
    .env({"HF_HOME": "/models", "PYTHONPATH": "/root/src"})
    # Bake both models into the image so a cold start doesn't download them.
    .run_commands(
        "python -c \"from sentence_transformers import SentenceTransformer, CrossEncoder; "
        f"SentenceTransformer('{EMBED_MODEL}'); CrossEncoder('{RERANK_MODEL}')\""
    )
    .add_local_dir("src", remote_path="/root/src")  # code + templates, added last
)

app = modal.App("papertrail", image=image)


@app.function(
    secrets=[modal.Secret.from_name("papertrail-secrets")],
    cpu=2.0,
    memory=2048,
    # One container only: the per-IP rate limit and the daily LLM-call cap are
    # in-memory counters, so a second container would double the spend cap.
    max_containers=1,
    scaledown_window=300,  # stay warm 5 min after the last request
    timeout=120,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    from papertrail.api.main import app as fastapi_app

    # Modal (and Vercel in front of it) are proxies: take the client IP from
    # X-Forwarded-For so slowapi limits each visitor, not the proxy.
    return ProxyHeadersMiddleware(fastapi_app, trusted_hosts="*")
