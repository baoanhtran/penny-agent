# Track 1 — Hybrid General-Purpose AI Agent

Router **local** (miễn phí) phân loại mỗi task rồi chọn đường trả lời để **tối ưu token**:

- Nhóm **dễ** (factual / sentiment / summarization / NER) → **model local** bundle trong
  image (Qwen2.5-3B Q4) → **0 token Fireworks**.
- Nhóm **khó, cần đúng tuyệt đối** (math / logic / debug / codegen) → **Fireworks API**
  với model phù hợp từng loại + trần token siết chặt.
- **Fallback 2 chiều:** local lỗi → thử Fireworks; Fireworks lỗi → thử local. Một task
  lỗi không bao giờ làm hỏng cả lần chạy.

Cách chấm: (1) **cổng chính xác 80%** (≈16/19 task); (2) trong số đã qua cổng, xếp theo
**tổng token Fireworks tăng dần**. Model local trả đúng = 0 token = hạng tốt nhất.

## Cấu trúc file

| File | Vai trò |
|------|---------|
| `agent.py` | Orchestrator: đọc task → route → chạy song song → ghi kết quả + metrics |
| `router.py` | `classify()` chấm điểm regex theo từng nhóm, ưu tiên specific → generic (miễn phí) |
| `config.py` | **Mọi cần gạt tinh chỉnh**: nhóm nào chạy local, model nào cho nhóm nào, trần token — đều override được qua env |
| `prompts.py` | System prompt ngắn theo từng nhóm (mỗi ký tự = 1 input token) |
| `local_llm.py` | Wrapper llama.cpp: lazy-load, thread-safe, tự fallback nếu load lỗi |
| `metrics.py` | Ghi `/output/metrics.json`: route, latency, token, và 2 chỉ số chẩn đoán accuracy |
| `fallbacks.py` | Câu trả lời chốt chặn theo từng nhóm — đảm bảo không bao giờ trả về `""` |
| `Dockerfile` | Cài deps (wheel CPU dựng sẵn) + **bundle model GGUF vào image** |
| `tasks.json` | 8 task mẫu phủ 8 nhóm để test local |
| `tests/tasks_dev.json` | 32 task dev (4/nhóm) kèm `expected_category` để chấm classifier |
| `tests/check_classifier.py` | Chấm `classify()` offline, không cần model/API |
| `tests/check_deadline.py` | Test hồi quy: deadline không được xóa kết quả đã xong |

## Kiểm tra nhanh (miễn phí, không cần model hay API key)

```bash
python tests/check_classifier.py   # phải 32/32
python tests/check_deadline.py     # phải OK
```

## Đọc `metrics.json` sau mỗi lần chạy

Hai chỉ số quan trọng nhất trong `run_summary`:

- **`wasted_reasoning_calls`** — số lời gọi Fireworks đã bị tính token nhưng trả về
  content **rỗng**. minimax-m3 là reasoning model: nó đốt token cho pass "thinking"
  vô hình trước khi sinh chữ, nên trần token quá thấp = trả tiền để nhận chuỗi rỗng.
  **Phải bằng 0**; nếu không, tăng `MAX_TOKENS` của nhóm đó.
- **`truncated_calls`** — số câu trả lời bị cắt giữa chừng ở `max_tokens`.
- **`fallbacks`** — số task phải dùng `fallbacks.py`. Trên một lần chạy khỏe mạnh
  phải bằng 0; khác 0 nghĩa là cả hai đường local và Fireworks đều hỏng.

## Cần gạt tinh chỉnh (trong `config.py`, override bằng env)

| Env | Ý nghĩa | Mặc định |
|-----|---------|----------|
| `LOCAL_CATEGORIES` | Nhóm trả bằng model local (còn lại → Fireworks) | `factual,sentiment,summarization,ner` |
| `FIREWORKS_MODEL_MAP` | Model Fireworks cho từng nhóm | `math=minimax-m3,logic=minimax-m3,debug=kimi-k2p7-code,codegen=kimi-k2p7-code,general=minimax-m3` |
| `LOCAL_ENABLED` | `0` = tắt hẳn model local (Fireworks-only) | `1` |
| `LOCAL_MODEL_PATH` | Đường dẫn GGUF trong image | `/models/model.gguf` |
| `LOCAL_CTX` / `LOCAL_THREADS` | Context window / số thread (VM = 2 vCPU) | `4096` / `2` |

> **Chiến lược:** khởi đầu Hybrid (mặc định) cho chắc qua cổng. Khi model local đã ổn ở
> nhóm nào, thêm nhóm đó vào `LOCAL_CATEGORIES` để cắt thêm token. Mục tiêu tối thượng:
> đẩy hết sang local (`LOCAL_CATEGORIES=factual,sentiment,summarization,ner,math,logic,debug,codegen`)
> để đạt **0 token** — nhưng chỉ khi vẫn qua cổng 80%.

## 1. Test logic ở máy (không cần model, nhanh)

```bash
pip install "openai>=1.30.0"
export INPUT_PATH=./tasks.json OUTPUT_PATH=./results.json
export FIREWORKS_API_KEY=... FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1
export ALLOWED_MODELS=minimax-m3,kimi-k2p7-code
export LOCAL_ENABLED=0            # tắt local để chỉ test đường Fireworks
python agent.py && cat results.json
```

## 2. Build image (bundle model, ~2GB tải về, image nén ~2.5GB < 10GB)

Image PHẢI có manifest `linux/amd64`, nếu không harness không pull được → 0 điểm.

```bash
# Windows/Intel/AMD/GitHub Actions (mặc định đã là amd64):
docker build -t ghcr.io/<user>/penny-agent:latest .

# Apple Silicon (M1/M2/M3) BẮT BUỘC:
docker buildx build --platform linux/amd64 \
  -t ghcr.io/<user>/penny-agent:latest --push .
```

## 3. Test image y hệt harness sẽ chạy

```bash
mkdir -p input output && cp tasks.json input/tasks.json
docker run --rm \
  --env-file .env \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  ghcr.io/<user>/penny-agent:latest
cat output/results.json
```

Kiểm tra: exit 0, `results.json` hợp lệ, mỗi entry có `task_id` + `answer`, log in
`[local] model loaded`, khởi động < 60s, mỗi answer < 30s.

## 4. Push public + nộp

```bash
# GHCR: cần Personal Access Token có scope write:packages
echo $CR_PAT | docker login ghcr.io -u <user> --password-stdin
docker push ghcr.io/<user>/penny-agent:latest
```

Đặt package **Public** (GHCR: Package settings → Change visibility → Public). Rồi nộp URL
image trên form hackathon.

- Rate limit: **10 lần nộp/giờ/đội** — test kỹ local trước khi tiêu một slot.
- Kiểm tra bộ đếm download của registry để biết harness đã pull image chưa.

## Checklist ràng buộc (đã xử lý)

- [x] Đọc `/input/tasks.json`, ghi `/output/results.json`, exit 0
- [x] Đọc env runtime; KHÔNG hardcode key/model; KHÔNG bundle `.env`
- [x] Mọi call Fireworks qua `FIREWORKS_BASE_URL`; model local = 0 token
- [x] JSON output luôn hợp lệ (try/except + fallback), schema `task_id`+`answer`
- [x] Timeout 27–28s/task (<30s) + 560s tổng (<10 phút); Fireworks chạy async song song
- [x] Trả lời tiếng Anh; model 3B Q4 vừa 4GB RAM/2 vCPU; image nén < 10GB
- [ ] **Bạn làm:** build `linux/amd64` → push public → test → nộp
