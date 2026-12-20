"""All tunable settings in one place. Every value can be overridden by an env var."""
import os
from dataclasses import dataclass, field


def _env(name: str, default, cast=str):
    value = os.getenv(name)
    return cast(value) if value not in (None, "") else default


@dataclass
class Settings:
    # Chunking (token counts are approximate: 1 token ~ 0.75 words)
    chunk_tokens: int = field(default_factory=lambda: _env("CHUNK_TOKENS", 300, int))
    overlap_ratio: float = field(default_factory=lambda: _env("OVERLAP_RATIO", 0.15, float))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env("TOP_K", 4, int))
    llm_top_k: int = field(default_factory=lambda: _env("LLM_TOP_K", 5, int))  # chunks retrieved for the LLM
    llm_context_words: int = field(default_factory=lambda: _env("LLM_CONTEXT_WORDS", 1000, int))  # prompt budget

    # Answering: below this confidence the app says "I don't know"
    min_confidence: float = field(default_factory=lambda: _env("MIN_CONFIDENCE", 0.40, float))
    max_sentences: int = field(default_factory=lambda: _env("MAX_SENTENCES", 2, int))

    # Storage (None = in memory)
    persist_dir: str | None = field(default_factory=lambda: _env("CHROMA_DIR", None))

    @property
    def overlap_tokens(self) -> int:
        return int(self.chunk_tokens * self.overlap_ratio)
