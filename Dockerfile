# Small, fast-starting base — keeps startup well under the 60s limit and the
# compressed image well under 10GB. No local models are bundled.
FROM python:3.11-slim

WORKDIR /app

# Install deps first so this layer caches across code edits.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy ONLY the code. Do not copy a .env file — the harness injects
# FIREWORKS_API_KEY / FIREWORKS_BASE_URL / ALLOWED_MODELS at runtime.
COPY agent.py .

# The container reads /input/tasks.json on start and writes /output/results.json.
CMD ["python", "agent.py"]
