"""All tunable settings in one place. Every value can be overridden by an env var."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default, cast=str):
    value = os.getenv(name)
    return cast(value) if value not in (None, "") else default


# USD per 1M tokens (input, output). Update if pricing changes.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Settings:
    # Chunking (token counts are approximate: 1 token ~ 0.75 words)
    chunk_tokens: int = field(default_factory=lambda: _env("CHUNK_TOKENS", 500, int))
    overlap_ratio: float = field(default_factory=lambda: _env("OVERLAP_RATIO", 0.15, float))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env("TOP_K", 4, int))
    # Cosine similarity of the best chunk below which we answer "I don't know"
    min_score: float = field(default_factory=lambda: _env("MIN_SCORE", 0.25, float))

    # Storage
    persist_dir: str = field(default_factory=lambda: _env("CHROMA_DIR", "chroma_db"))

    # LLM
    model: str = field(default_factory=lambda: _env("LLM_MODEL", "claude-opus-5-5"))
    effort: str = field(default_factory=lambda: _env("LLM_EFFORT", "low"))
    max_tokens: int = field(default_factory=lambda: _env("MAX_TOKENS", 4000, int))

    @property
    def overlap_tokens(self) -> int:
        return int(self.chunk_tokens * self.overlap_ratio)
