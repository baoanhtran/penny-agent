# Track 1 hybrid agent: small Fireworks client + a bundled local GGUF model.
# Target is linux/amd64 (the judging VM). On Apple Silicon build with:
#   docker buildx build --platform linux/amd64 --tag <img> --push .
FROM python:3.11-slim

WORKDIR /app

# --- Python deps ---------------------------------------------------------- #
# llama-cpp-python is pulled from the prebuilt CPU wheel index, so we don't need
# gcc/cmake in the image (smaller, faster build, no compile step).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# --- Local model weights (baked into the image — no runtime download) ----- #
# ~1.93 GB Q4_K_M quant of Qwen2.5-3B-Instruct: fits the 4 GB / 2 vCPU VM and
# keeps the compressed image well under 10 GB. Override MODEL_URL to swap it
# (e.g. the 1.5B quant for more RAM/speed headroom).
ARG MODEL_URL=https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf
RUN mkdir -p /models && \
    python -c "import urllib.request; urllib.request.urlretrieve('${MODEL_URL}', '/models/model.gguf')" && \
    python -c "import os; assert os.path.getsize('/models/model.gguf') > 500_000_000, 'model download looks truncated'"

# --- Agent code ----------------------------------------------------------- #
# Copy only the Python sources. Never bundle a .env — the harness injects
# FIREWORKS_API_KEY / FIREWORKS_BASE_URL / ALLOWED_MODELS at runtime.
COPY agent.py config.py router.py prompts.py local_llm.py metrics.py fallbacks.py ./

# Reads /input/tasks.json, writes /output/results.json, exits 0.
CMD ["python", "agent.py"]
