# AMD Developer Hackathon: ACT II
## Track 1: AI Agent Đa Năng (General-Purpose AI Agent) — Đề bài

> Đây là bản dịch tiếng Việt của đề bài chính thức. Các định danh kỹ thuật
> (đường dẫn file, tên biến môi trường, tên model, đoạn code, JSON) được **giữ
> nguyên bản gốc** để tránh sai lệch khi triển khai.

---

## Bạn đang xây gì

Một **AI agent** xử lý được nhiều loại nhiệm vụ dạng ngôn ngữ tự nhiên trải trên
nhiều nhóm năng lực khác nhau, sử dụng các model của **Fireworks AI** một cách
**hiệu quả nhất có thể** (tức tốn ít token nhất).

---

## Các nhóm năng lực (Capability categories)

Agent của bạn sẽ được đánh giá trên **cả tám nhóm** dưới đây. Hãy xây dựng để đáp
ứng **tất cả**:

| # | Nhóm năng lực | Nội dung bao gồm |
|---|---------------|------------------|
| 1 | **Kiến thức thực tế** (Factual knowledge) | Giải thích khái niệm, định nghĩa, và cách mọi thứ vận hành |
| 2 | **Suy luận toán học** (Mathematical reasoning) | Số học nhiều bước, phần trăm, bài toán đố, phép chiếu/dự báo (projections) |
| 3 | **Phân loại cảm xúc** (Sentiment classification) | Gán nhãn cảm xúc **và** giải thích lý do phân loại |
| 4 | **Tóm tắt văn bản** (Text summarisation) | Cô đọng đoạn văn theo một định dạng hoặc ràng buộc độ dài cụ thể |
| 5 | **Nhận dạng thực thể** (Named entity recognition) | Trích xuất và gán nhãn thực thể (người, tổ chức, địa điểm, ngày) |
| 6 | **Gỡ lỗi code** (Code debugging) | Xác định lỗi trong đoạn code và cung cấp bản sửa đúng |
| 7 | **Suy luận logic / diễn dịch** (Logical / deductive reasoning) | Câu đố dựa trên ràng buộc, phải thỏa mãn **tất cả** điều kiện |
| 8 | **Sinh code** (Code generation) | Viết hàm đúng, có cấu trúc tốt, từ một đặc tả cho trước |

---

## Nộp gì (What to submit)

Một **Docker image** được push lên một **registry công khai** (ví dụ: GitHub
Container Registry, Docker Hub).

> Xem thêm phần **Yêu cầu kiến trúc image** (Image Architecture requirement) ở
> cuối tài liệu.

Container của bạn **bắt buộc phải**:

### 1. Đọc task từ `/input/tasks.json` khi khởi động

```json
[
  { "task_id": "t1", "prompt": "Summarise the following text in one sentence: ..." },
  { "task_id": "t2", "prompt": "..." }
]
```

### 2. Ghi kết quả ra `/output/results.json` trước khi thoát

```json
[
  { "task_id": "t1", "answer": "..." },
  { "task_id": "t2", "answer": "..." }
]
```

---

## Biến môi trường (Environment variables)

Bộ chấm (harness) sẽ **tiêm (inject)** các biến này vào lúc chạy. Hãy **đọc chúng
từ môi trường**: **không** hardcode giá trị và **không** đóng gói file `.env` vào
image.

```python
import os

api_key = os.environ["FIREWORKS_API_KEY"]      # do harness cung cấp — không dùng key riêng của bạn
base_url = os.environ["FIREWORKS_BASE_URL"]     # định tuyến TẤT CẢ lời gọi Fireworks qua URL này
models = os.environ["ALLOWED_MODELS"].split(",") # danh sách model ID chính xác, công bố ngày khai mạc
```

Khi phát triển ở máy (local development), bạn có thể dùng file `.env`, nhưng
container nộp lên **phải đọc các biến này thuần túy từ môi trường**: harness sẽ
tiêm giá trị thật vào lúc chấm.

| Biến | Mô tả |
|------|-------|
| `FIREWORKS_API_KEY` | Do harness cung cấp — dùng key này, **không** dùng key riêng của bạn |
| `FIREWORKS_BASE_URL` | Base URL cho mọi lời gọi Fireworks API — **bắt buộc** dùng để cấu hình client |
| `ALLOWED_MODELS` | Danh sách (ngăn cách bởi dấu phẩy) các model ID Fireworks AI được phép, **công bố vào ngày khai mạc** |

> **Cập nhật ngày khai mạc (6/7/2026):** Danh sách `ALLOWED_MODELS` đã được công bố:
>
> ```
> minimax-m3, kimi-k2p7-code, gemma-4-31b-it, gemma-4-26b-a4b-it, gemma-4-31b-it-nvfp4
> ```

> **Quan trọng:** Mọi lời gọi API **phải** đi qua `FIREWORKS_BASE_URL`. Những lời
> gọi đi vòng, bỏ qua URL này sẽ **không được ghi nhận** và bài nộp sẽ bị tính
> **zero token**. **Không** hardcode model ID: hãy đọc từ `ALLOWED_MODELS` lúc chạy.

---

## Luật (Rules) — Track 1

- Thoát với **exit code 0** khi thành công, **khác 0** khi thất bại.
- Thời gian chạy tối đa: **10 phút**.
- Chỉ được dùng các model trong `ALLOWED_MODELS`; gọi model khác sẽ **làm vô hiệu**
  bài nộp.
- `/output/results.json` **phải là JSON hợp lệ**; output sai định dạng bị tính
  **zero**.
- Model cục bộ và token dùng cục bộ được tính là **zero** cho điểm cuối cùng; **mọi
  inference phải đi qua Fireworks AI** thông qua `FIREWORKS_BASE_URL`.
- **Không** hardcode hoặc cache câu trả lời; khâu chấm dùng các **biến thể prompt
  chưa từng thấy** (unseen prompt variants).
- Kích thước image **sau nén không được vượt quá 10GB** — image lớn hơn bị từ chối
  trước khi pull.
- Bài nộp bị **giới hạn tần suất: 10 lần/giờ/đội** (10 per hour per team).

---

## Cách chấm điểm (Scoring)

1. **Cổng chính xác (Accuracy gate):** một **LLM-Judge** đánh giá từng câu trả lời
   dựa trên ý đồ mong đợi. Các bài nộp **dưới ngưỡng chính xác** sẽ bị **loại khỏi
   bảng xếp hạng**.
2. **Hiệu suất token (Token efficiency):** những bài **đã qua cổng chính xác** được
   xếp hạng theo **tổng số token tăng dần**, đo bởi proxy chấm điểm. **Càng ít
   token, hạng càng cao.**

---

## Luật chung (General rules — áp dụng cho mọi track)

- Container **phải khởi động và sẵn sàng trong vòng 60 giây**.
- Thời gian phản hồi **mỗi request phải dưới 30 giây**.
- **Mọi phản hồi phải bằng tiếng Anh** (English).
- **Không** hardcode hoặc cache câu trả lời cho các input cụ thể — khâu chấm dùng
  các **biến thể chưa từng thấy**.
- Image của container **phải public để pull được tại thời điểm nộp**.

---

## Yêu cầu kiến trúc image (Image architecture requirement)

Máy ảo chấm điểm (judging VM) chạy **`linux/amd64`**. Image của bạn **phải chứa
manifest `linux/amd64`**, nếu không sẽ **fail khi pull và bị tính zero**.

Nếu bạn build trên **Apple Silicon (M1/M2/M3)**, thêm `--platform linux/amd64` vào
lệnh build:

```shell
docker buildx build --platform linux/amd64 --tag your-image:latest --push .
```

Các bản build `linux/amd64` tiêu chuẩn (ví dụ build trên Intel/AMD hoặc GitHub
Actions) thì **bình thường, không cần thay đổi gì**.
