from papertrail.config import Settings, get_settings


def _fresh(monkeypatch, **env):
    for key in ("DATABASE_URL", "POSTGRES_HOST"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": None})
    get_settings.cache_clear()
    try:
        return get_settings().database_url
    finally:
        get_settings.cache_clear()


def test_database_url_env_wins(monkeypatch):
    url = "postgresql://u:p@example.neon.tech/db?sslmode=require"
    assert _fresh(monkeypatch, DATABASE_URL=url) == url


def test_database_url_built_from_parts_when_unset(monkeypatch):
    assert _fresh(monkeypatch, POSTGRES_HOST="db").startswith("postgresql://papertrail:papertrail@db:5432/")
