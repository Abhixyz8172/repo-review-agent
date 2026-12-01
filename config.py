from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .errors import ConfigError


@dataclass(frozen=True)
class Settings:
    api_key: str = "test"
    base_url: str | None = None
    model: str = "gpt-4o-mini"
    github_token: str | None = None
    max_steps: int = 25
    max_consecutive_failures: int = 3
    max_nudges: int = 3
    tool_retries: int = 2
    request_timeout: float = 20.0
    llm_timeout: float = 90.0

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **{k: v for k, v in kw.items() if v is not None})


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_settings() -> Settings:
    """Read configuration from environment variables (and an optional .env file)."""
    _load_dotenv()
    base_url = os.getenv("LLM_BASE_URL") or None
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    if not api_key:
        if base_url and ("localhost" in base_url or "127.0.0.1" in base_url):
            api_key = "local"  # Ollama and similar servers ignore the key
        else:
            raise ConfigError(
                "No API key found. Set LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL) "
                "in your environment or in a .env file. See README.md."
            )
    return Settings(
        api_key=api_key,
        base_url=base_url,
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        github_token=os.getenv("GITHUB_TOKEN") or None,
    )
