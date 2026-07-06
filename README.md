# Track 1 — General-Purpose AI Agent (starter kit)

Bộ khung tối thiểu, chạy được, cho Track 1. Đọc `/input/tasks.json`, gọi Fireworks
AI qua base URL do harness cung cấp, ghi `/output/results.json`, thoát code 0.

## Cấu trúc

- `agent.py` — logic chính: đọc task → phân loại bằng keyword (miễn phí, không tốn
  token) → gọi Fireworks async song song → ghi kết quả.
- `Dockerfile` — base Python slim, khởi động nhanh, đọc env lúc runtime.
- `requirements.txt` — chỉ cần thư viện `openai` (Fireworks tương thích chuẩn OpenAI).
- `tasks.json` — mẫu 8 loại nhiệm vụ để test cục bộ.
- `.env.example` — mẫu biến môi trường (đã điền `ALLOWED_MODELS` công bố ngày khai
  mạc); copy thành `.env` để test, không commit `.env` thật.
- `.gitignore` — chặn `.env` và các file test cục bộ khỏi bị push lên GitHub.

## Chạy thử ở máy (local)

Copy `.env.example` thành `.env` rồi điền `FIREWORKS_API_KEY` của bạn (danh sách
`ALLOWED_MODELS` đã điền sẵn theo model công bố ngày khai mạc):

```bash
cp .env.example .env
# mở .env và điền FIREWORKS_API_KEY thật của bạn

set -a; source .env; set +a

# Trỏ đường dẫn vào file mẫu ở thư mục hiện tại
export INPUT_PATH="./tasks.json"
export OUTPUT_PATH="./results.json"

pip install -r requirements.txt
python agent.py
cat results.json
```

## Build + push image (public registry)

Image PHẢI có manifest `linux/amd64`, nếu không harness không pull được → 0 điểm.

Trên Mac Apple Silicon (M1/M2/M3), build kèm `--platform linux/amd64`:

```bash
docker buildx build --platform linux/amd64 \
  --tag ghcr.io/<user>/track1-agent:latest --push .
```

Trên Intel/AMD hoặc GitHub Actions thì build thường là được:

```bash
docker build -t ghcr.io/<user>/track1-agent:latest .
docker push ghcr.io/<user>/track1-agent:latest
```

Nhớ đặt package ở chế độ **public** để harness pull được lúc nộp.

## Test image y như harness sẽ chạy

```bash
mkdir -p input output
cp tasks.json input/tasks.json
docker run --rm \
  --env-file .env \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  ghcr.io/<user>/track1-agent:latest
cat output/results.json
```

## Chiến lược tinh chỉnh (đúng thứ tự)

Chấm 2 giai đoạn: (1) **cổng chính xác** — trượt là bị loại; (2) trong số đã qua cổng,
xếp theo **tổng token tăng dần**. Vậy nên:

1. **Đạt độ đúng trước.** Đừng bóp token đến mức trượt cổng. Có baseline đúng đã.
2. **Rồi mới giảm token.** Các đòn bẩy có sẵn trong code, chỉ việc chỉnh:
   - `SYSTEM_PROMPT`: càng ngắn càng ít token input. Cắt tối đa.
   - `CATEGORY_MAX_TOKENS`: hạ trần output cho từng loại tới mức thấp nhất mà vẫn
     đúng. Loại "rẻ" (sentiment/NER/summary) nên để trần thật thấp.
   - Tránh chain-of-thought dài; chỉ để model suy luận ở toán/logic/code.

3. **`ALLOWED_MODELS` đã công bố** (xem `.env.example`): cân nhắc định tuyến từng
   loại sang model phù hợp (xem chỗ `# TODO on launch day` trong `agent.py`). Chọn
   model đủ giỏi để qua cổng nhưng không sinh dư thừa.

## Checklist ràng buộc (đã xử lý trong khung này)

- [x] Đọc `/input/tasks.json`, ghi `/output/results.json`, exit 0.
- [x] Đọc env lúc runtime; KHÔNG hardcode key/model, KHÔNG bundle `.env`.
- [x] Mọi call đi qua `FIREWORKS_BASE_URL`.
- [x] JSON output luôn hợp lệ kể cả khi vài task lỗi (bọc try/except).
- [x] Timeout 28s/task (< 30s) và 570s tổng (< 10 phút); gọi async song song.
- [x] Trả lời bằng tiếng Anh (ép trong system prompt).
- [x] Base image nhẹ → khởi động < 60s, image nén < 10GB.
- [ ] **Bạn tự làm:** build `linux/amd64`, push public, test, rồi nộp (tối đa 10
      lần nộp/giờ/đội — test kỹ local trước).
