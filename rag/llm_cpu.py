"""A small instruction-tuned model running on the CPU with llama.cpp: no GPU, no API key, no quota.

Default: Qwen2.5-1.5B-Instruct, 4-bit GGUF (~1.1 GB). Override with LLM_REPO / LLM_FILE.
"""
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

DEFAULT_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def cpu_limit() -> int:
    """CPUs this container may really use: os.cpu_count() reports the whole host (e.g. 192 on a Space)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:  # cgroup v2 quota, e.g. "200000 100000" = 2 CPUs
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            n = min(n, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return max(1, n)


class CpuLLM:
    def __init__(self, repo: str | None = None, filename: str | None = None, n_ctx: int = 4096,
                 max_tokens: int = 320):
        from llama_cpp import Llama  # imported here so the rest of the app works without it

        self.repo = repo or os.getenv("LLM_REPO", DEFAULT_REPO)
        self.filename = filename or os.getenv("LLM_FILE", DEFAULT_FILE)
        threads = int(os.getenv("LLM_THREADS", "0")) or cpu_limit()
        t = time.perf_counter()
        self.llm = Llama.from_pretrained(self.repo, self.filename, n_ctx=n_ctx, n_threads=threads,
                                         n_threads_batch=threads, n_batch=512, verbose=False)
        self.max_tokens = max_tokens
        self.lock = threading.Lock()  # one generation at a time; llama.cpp state isn't thread-safe
        print(f"[llm] {self.filename} loaded in {time.perf_counter() - t:.1f}s, {threads} threads "
              f"(host reports {os.cpu_count()})", flush=True)

    @property
    def name(self) -> str:
        return self.repo.split("/")[-1].removesuffix("-GGUF")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Yield the answer piece by piece."""
        with self.lock:
            t, n = time.perf_counter(), 0
            for part in self.llm.create_chat_completion(messages, max_tokens=self.max_tokens, temperature=0.0,
                                                        repeat_penalty=1.08, stream=True):
                delta = part["choices"][0]["delta"].get("content")
                if delta:
                    n += 1
                    yield delta
            print(f"[llm] prompt {self.llm.n_tokens - n} tokens; {n} pieces in {time.perf_counter() - t:.1f}s",
                  flush=True)

    def __call__(self, messages: list[dict]) -> str:
        return "".join(self.stream(messages))
