"""
In-process local model (llama.cpp / GGUF) — the free-token half of the router.

Design points that matter on the 4 GB / 2 vCPU grading VM:

  * Lazy load: the model is only loaded on first use, and a load failure (e.g.
    out of memory) is caught and remembered so the agent silently falls back to
    Fireworks instead of crashing. Never let a local problem fail the run.
  * Serialized: llama.cpp is not safe to call concurrently, and the CPU is the
    bottleneck anyway, so a lock funnels local generations one at a time.
  * `llama_cpp` is imported lazily so this module (and the whole agent) still
    imports on a machine without the wheel installed — handy for logic tests.
"""

import sys
import threading

import config


class LocalLLM:
    def __init__(self) -> None:
        self._llm = None
        self._failed = False
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._llm is not None or self._failed:
            return
        with self._lock:
            if self._llm is not None or self._failed:
                return
            try:
                from llama_cpp import Llama  # imported lazily on purpose

                self._llm = Llama(
                    model_path=config.LOCAL_MODEL_PATH,
                    n_ctx=config.LOCAL_CTX,
                    n_threads=config.LOCAL_THREADS,
                    n_gpu_layers=0,
                    verbose=False,
                )
                print("[local] model loaded", file=sys.stderr)
            except Exception as e:  # OOM, missing file, missing wheel, ...
                print(f"[local] load failed, falling back to Fireworks: {e}",
                      file=sys.stderr)
                self._failed = True

    def available(self) -> bool:
        """True if the local model is (or can be) loaded."""
        if not config.LOCAL_ENABLED:
            return False
        self._ensure_loaded()
        return self._llm is not None

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        """Blocking chat completion. Call via asyncio.to_thread from the agent."""
        self._ensure_loaded()
        if self._llm is None:
            raise RuntimeError("local model unavailable")
        with self._lock:  # serialize: llama.cpp is single-threaded here
            out = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=0.0,
            )
        return (out["choices"][0]["message"]["content"] or "").strip()


# Module-level singleton shared across all tasks.
local_llm = LocalLLM()
