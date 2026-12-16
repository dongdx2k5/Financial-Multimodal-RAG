# Multimodal RAG Financial

Ứng dụng đọc hiểu báo cáo tài chính tiếng Việt theo kiến trúc **Hybrid Local + Google Colab GPU**:
- **Chạy trên máy Local**: Giao diện Split-Pane Web UI (kèm bảng số liệu, bảng cấu trúc trích xuất, duyệt đề xuất VLM 1 chạm & tô sáng `bbox` cấp ô/dòng trên PDF), lưu trữ `SQLite + FTS5` hoặc `PostgreSQL + pgvector (HNSW)`, Knowledge Graph `NetworkX` hoặc `Neo4j`, kiểm tra đẳng thức kế toán kép **Thông tư 200/2014 & Thông tư 99/2025**, và bộ tính toán `Decimal` tất định.
- **Chạy trên Google Colab T4+ (tùy chọn)**: API suy luận GPU (`scripts/colab_gpu_server.py` + `colab_gpu_worker.ipynb`) chạy **`PaddleOCR-VL-1.8`** (thuần PyTorch `transformers`, fallback `SLANet_plus`) bóc bảng kết hợp `DocLayout-YOLO` + `RapidOCR` + `VietOCR`, VLM **`Qwen2.5-VL-3B-Instruct`** 4-bit (đọc biểu đồ ảnh, đối chiếu dòng lỗi VLM recovery, phân tích ý định, tổng hợp thuyết minh có trích dẫn) và Dense Embeddings **`BAAI/bge-m3`** FP16. **Không dùng Ollama local.**

Đây là MVP phục vụ nghiên cứu và hỗ trợ đọc báo cáo, không phải công cụ kiểm toán
hay tư vấn đầu tư. Luôn đối chiếu số liệu quan trọng với PDF gốc.

## Mục lục

- [Chức năng và kiến trúc](#chức-năng-và-kiến-trúc)
- [Yêu cầu môi trường](#yêu-cầu-môi-trường)
- [Cài đặt trên Windows](#cài-đặt-trên-windows)
- [Chạy trong Antigravity](#chạy-trong-antigravity)
- [Bật OCR cho PDF scan](#bật-ocr-cho-pdf-scan)
- [Sử dụng ứng dụng](#sử-dụng-ứng-dụng)
- [Cấu hình](#cấu-hình)
- [API và dòng lệnh](#api-và-dòng-lệnh)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Dataset](#dataset)
- [Kiểm thử](#kiểm-thử)
- [Xử lý lỗi thường gặp](#xử-lý-lỗi-thường-gặp)
- [Giới hạn và bảo vệ dữ liệu](#giới-hạn-và-bảo-vệ-dữ-liệu)

## Chức năng và kiến trúc

| Nhóm | Đã triển khai |
|---|---|
| Tài liệu | Upload PDF, TXT, HTML/HTM, MD; giới hạn upload 50 MiB; giữ bản sao tài liệu gốc |
| PDF scan | OCR tiếng Việt/Anh (`Tesseract`, `VietOCR` hoặc Colab GPU `DocLayout-YOLO + PaddleOCR-VL-1.8 / SLANet_plus`), cell-level fallback cho ô gộp cột, cache theo trang & nối bảng đa trang |
| Số liệu | Chỉ tiêu, giá trị, đơn vị (`VND`, `đồng`, `nghìn/triệu/tỷ đồng`), kỳ, phạm vi riêng/hợp nhất, chuẩn `TT99`/`TT200`, trang và tọa độ `bbox` từng dòng/ô |
| Kiểm tra | Bộ luật kép `TT99` (gồm mã `21` tùy chọn) & `TT200`, đối chiếu chéo LCTT–CĐKT, Targeted VLM Recovery gợi ý sửa dòng lệch để duyệt tay |
| Tổng quan | Doanh thu, lợi nhuận, tài sản (`270`/`280`), vốn chủ sở hữu, chi phí tài chính/lãi vay, dòng tiền, tiền cuối kỳ, so sánh liên chuẩn `/compare` |
| Hỏi đáp | Deterministic QA + `calculator.py` `Decimal`; Hybrid Retrieval (`TF-IDF` + `FTS5`/`Postgres unaccent` + `pgvector` + Graph `EXPLAINED_BY`/`SUB_ITEM_OF`); Colab VLM tổng hợp khi có nguồn & hậu kiểm số liệu |
| Truy nguồn | Mở PDF/trang/tô cam `fact.bbox` hoặc `chunk.bbox`; bảng cấu trúc `/tables`; đồ thị `/graph`; xuất phân tích JSON |
| Vận hành | Nạp nền, tiến độ từng trang, lịch sử tác vụ và trạng thái ứng dụng |

```text
PDF / TXT / HTML / MD
        │
        ▼
Đọc text, bảng gốc / OCR nếu là ảnh scan (Local hoặc Colab GPU PaddleOCR-VL-1.8)
        │
        ▼
Chunks + FinancialFacts (tự nhận diện chuẩn TT200 vs TT99, đơn vị, kỳ, bbox)
        │
        ├── Kiểm tra công thức TT200/TT99 & Targeted VLM Recovery (đề xuất duyệt tay)
        ▼
Storage (SQLite+FTS5 / PostgreSQL+pgvector) + Graph (NetworkX / Neo4j)
        │
        ▼
Câu hỏi + báo cáo được chọn
        ├── Số liệu / tỷ số / so sánh → Deterministic QA + calculator Decimal
        ├── Có use_llm & COLAB_GPU_URL → parse_intent → Deterministic QA
        │                                 hoặc synthesize → hậu kiểm validate_output
        └── Chưa có luật / thiếu bằng chứng → Hybrid Retrieval (evidence_only)
```

`V` gồm `Company`, `Report`, `Period`, `Metric`, `Fact`, `Chunk` với các cạnh `HAS_REPORT`, `FOR_PERIOD`, `MENTIONS`, `NEXT`, `HAS_FACT`, `MEASURES`, `SUPPORTED_BY`, `EXPLAINED_BY`, `SUB_ITEM_OF`. Graph được dựng theo quy tắc xác định kết hợp bố cục và chuẩn kế toán; khi không cấu hình Colab GPU/Neo4j/Postgres, toàn bộ pipeline chạy 100% offline trên local `SQLite + NetworkX`.
Xem [kiến trúc chi tiết và schema](docs/ARCHITECTURE.md).

## Yêu cầu môi trường

- Python **3.11** là phiên bản dùng kiểm thử; package khai báo Python từ 3.11.
- Git để clone/cập nhật mã nguồn.
- Không cần Ollama hoặc OpenAI SDK để chạy hỏi đáp.
- Internet cho lần cài thư viện và bộ ngôn ngữ OCR. Sau khi tải đủ,
  luồng xử lý tài liệu và hỏi đáp chạy local.
- Máy đã chạy thử: i5-1240P, RAM 16 GB, Intel Iris Xe. Đây không phải cấu hình tối thiểu
  được bảo đảm; OCR CPU có thể chậm.

Repository **không chứa** `.venv`, `.env`, Ollama executable, model, PDF người dùng
hoặc kho chỉ mục đã nạp. Máy mới phải cài môi trường và nạp tài liệu lại.

## Cài đặt trên Windows

Các lệnh dưới đây chạy trong **PowerShell**, không cần activate virtual environment.

### 1. Lấy mã nguồn

Nếu chưa có thư mục dự án:

```powershell
New-Item -ItemType Directory -Force -Path C:\DXD | Out-Null
cd C:\DXD
git clone --branch main https://github.com/dongdx2k5/Financial-Multimodal-RAG.git Multimodal-RAG-Financial
cd .\Multimodal-RAG-Financial
```

Nếu đã có dự án ở `C:\DXD\Multimodal-RAG-Financial`, mở đúng thư mục đó;
không clone đè và không tạo lại môi trường đang dùng tốt.

### 2. Cài packages và tạo cấu hình

Nếu máy không có `py`, dùng `python` sau khi kiểm tra phiên bản.

```powershell
cd C:\DXD\Multimodal-RAG-Financial
if (-not (Test-Path -LiteralPath .venv)) {
    py -3.11 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

Không ghi đè `.env` đang dùng; không cần điền API key.

### 3. Khởi động web — không cần Ollama

```powershell
cd C:\DXD\Multimodal-RAG-Financial
.\.venv\Scripts\python.exe -m uvicorn financial_rag.api:app --host 127.0.0.1 --port 8000
```

- Giao diện: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- Thử API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Kiểm tra ứng dụng: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

Giữ terminal chạy, nhấn **Ctrl+C** để dừng web. Chỉ dùng **một server worker**;
không chạy nhiều tiến trình cùng ghi vào `data`.

### Lệnh tắt trên máy đã cấu hình tại C:\DXD

```powershell
cd C:\DXD\Multimodal-RAG-Financial
powershell -ExecutionPolicy Bypass -File .\start-local.ps1
```

Script chạy Python của `.venv` trong chính thư mục dự án, không khởi động Ollama.
Script không tự cài Python packages hoặc OCR.

## Chạy trong Antigravity

Mở thư mục chứa `pyproject.toml` và `README.md`, rồi chạy các lệnh PowerShell phía trên.
Antigravity là môi trường mở/chỉnh sửa dự án; ứng dụng chạy bằng Python/FastAPI.
Không cần `npm install` hoặc API key chỉ để chạy ứng dụng này.

Xem [hướng dẫn Antigravity từng bước](docs/ANTIGRAVITY.md): mở project,
chọn Python, chạy trên máy đã cài sẵn và kiểm tra kết nối.

## Bật OCR cho PDF scan

PDF có thể bôi chọn chữ thường đọc được trực tiếp. PDF là ảnh scan cần OCR:

```powershell
cd C:\DXD\Multimodal-RAG-Financial
powershell -ExecutionPolicy Bypass -File .\scripts\setup-ocr.ps1 -IncludeBest
```

Script tải `vie.traineddata` và `eng.traineddata` từ kho Tesseract chính thức vào
`data/tessdata` và `data/tessdata-best`. Bỏ `-IncludeBest` nếu chỉ cần bộ fast.
PyMuPDF dùng Tesseract qua thư viện; luồng này không gọi executable Tesseract riêng.

Sửa các dòng tương ứng trong `.env` (đổi đường dẫn nếu đặt dự án ở nơi khác):

```dotenv
OCR_ENABLED=true
OCR_LANGUAGE=vie+eng
TESSDATA_PREFIX=C:/DXD/Multimodal-RAG-Financial/data/tessdata
TESSDATA_BEST_PREFIX=C:/DXD/Multimodal-RAG-Financial/data/tessdata-best
```

Chỉ đặt `TESSDATA_BEST_PREFIX` nếu đã tải bộ best. Restart web sau khi sửa `.env`,
rồi nạp lại PDF. Lần OCR đầu có thể lâu; những lần sau có thể dùng cache.
Bộ đọc bảng hiện tập trung vào báo cáo Việt Nam hai cột kỳ, mã chỉ tiêu, đơn vị VND.

## Sử dụng ứng dụng

1. Upload tài liệu; điền mã cổ phiếu và năm nếu biết. Bản gốc không bị chỉnh sửa.
2. Theo dõi tiến độ nạp nền. Đợi hoàn tất rồi chọn đúng báo cáo.
3. Xem tổng quan, facts và cảnh báo chất lượng. Giá trị thiếu/không khớp cần kiểm tra nguồn.
4. Đặt câu hỏi phù hợp tài liệu, ví dụ “Doanh thu thuần quý 1 năm 2026 là bao nhiêu?”,
   “Biên lợi nhuận gộp quý 1 năm 2026?”, “Báo cáo quy định khi nào ghi nhận doanh thu bán hàng?”.
5. Đọc nhãn kết quả: đã trả lời / chỉ có đoạn liên quan / cần làm rõ / chưa đủ bằng chứng.
   Mở “Cách tạo kết quả” để xem các bước xử lý. Câu hỏi chính sách chỉ trả đoạn liên quan,
   chưa tự xác định điều kiện hay nguyên nhân.
6. Mở nguồn theo trang/vùng PDF, xem graph hoặc tải JSON phân tích để kiểm tra tiếp.

Số trang nguồn là vị trí trang PDF tính từ 1, có thể khác số trang in trên báo cáo.
Chỉ đánh dấu vùng màu cam khi chunk có tọa độ; nếu thiếu tọa độ, xem trang và đoạn trích.
Kết quả tìm kiếm không được coi là câu trả lời đã xác minh. Câu ngoài phạm vi sẽ không được đoán.

## Cấu hình

Đọc từ `.env` ở gốc repository; khởi động lại server sau khi thay đổi.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `STORAGE_BACKEND` / `POSTGRES_DSN` / `EMBEDDING_DIM` | `sqlite` | Chọn `sqlite` (`FTS5`) hoặc `postgres` (`pgvector` HNSW khi đặt `EMBEDDING_DIM`) |
| `GRAPH_BACKEND` / `NEO4J_*` | `networkx` | Chọn `networkx` hoặc `neo4j` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`) |
| `COLAB_GPU_URL` / `COLAB_API_TOKEN` | Chưa đặt | URL HTTPS tunnel và Bearer token của Colab GPU Worker (`colab_gpu_worker.ipynb`) |
| `COLAB_TIMEOUT` / `COLAB_LOCK_TIMEOUT` | `120` / `3.0` | Timeout HTTP (giây) và thời gian chờ khóa `_generation_lock` khi gọi Colab |
| `COLAB_OCR_ENABLED` / `COLAB_OCR_WORKERS` / `COLAB_OCR_DPI` | `false` / `2` / `200` | Bật gửi trang scan lên Colab GPU OCR, số luồng prefetch và DPI render |
| `COLAB_TABLE_PIPELINE_ENABLED` / `COLAB_TABLE_ENGINE` | `false` / `paddleocr_vl` | Bật `/v1/page/parse`; chọn `paddleocr_vl` (`PaddleOCR-VL-1.8`, fallback `slanet_plus`) hoặc `slanet_plus` |
| `COLAB_EMBEDDINGS_ENABLED` / `COLAB_CHART_ENABLED` / `COLAB_VLM_RECOVERY_ENABLED` | `false` / `true` / `false` | Bật Dense Embeddings (`bge-m3`), đọc biểu đồ bằng VLM và đề xuất sửa lỗi OCR tự động |
| `COLAB_CACHE_TAG` / `EXTRACT_STRUCTURED_TABLE_FACTS` | Chưa đặt / `false` | Tag bất hiệu cache OCR khi đổi model Colab; cho phép tạo `FinancialFact` từ `structured_tables` |
| `LAYOUT_BACKEND` / `LAYOUT_FORMAT` / `LAYOUT_MODEL_PATH` | `none` / `auto` | Phát hiện vùng bảng/biểu đồ (`none`, `heuristic`, `yolo`, `colab_gpu`) |
| `OCR_ENABLED` / `OCR_BACKEND` / `OCR_LANGUAGE` / `OCR_FALLBACK_TO_TESSERACT` | `false` / `tesseract` / `vie+eng` / `true` | Bật OCR và chọn backend cục bộ (`tesseract`, `vietocr`, `colab_gpu`) |
| `TABLE_BACKEND` / `TABLE_MODEL_PATH` / `TABLE_CELL_OCR_FALLBACK` | `none` / — / `true` | Chọn backend nhận diện cấu trúc bảng (`none`, `slanet_plus`, `colab_gpu`) và cell fallback |
| `DATA_DIR` / `CHUNK_SIZE` / `CHUNK_OVERLAP` / `RETRIEVAL_TOP_K` | `<repo>/data` / `900` / `120` / `5` | Thư mục lưu dữ liệu và tham số chunking / truy xuất |

Nếu không cấu hình `COLAB_GPU_URL`, toàn bộ hệ thống chạy offline 100% cục bộ theo chế độ tất định.

## API và dòng lệnh

Schema request/response đầy đủ nằm trong `/docs` khi server đang chạy.

| Endpoint | Chức năng |
|---|---|
| `GET /health` | Trạng thái hệ thống, SQLite FTS5, layout backend, Colab GPU và kích thước chỉ mục |
| `GET /health/colab` | Kiểm tra kết nối và VRAM GPU trên Google Colab Worker |
| `POST /ingest` | Multipart `file`, tùy chọn `ticker`, `year`, `background=true` để nạp nền |
| `GET /jobs`, `GET /jobs/{job_id}` | Lịch sử và tiến độ nạp (lưu trong SQLite) |
| `GET /documents` | Danh sách báo cáo và ID |
| `DELETE /documents/{id}` | Xóa báo cáo khỏi SQLite, FTS5, Graph và file upload |
| `GET /documents/{id}/analysis` | Metadata, facts, kiểm tra chất lượng, tổng quan |
| `PATCH /facts/{fact_id}` | Xác minh thủ công, duyệt đề xuất VLM hoặc chỉnh sửa giá trị và chạy lại kiểm tra |
| `POST /documents/{id}/recover-vlm` | Chạy Targeted VLM Recovery trên các dòng thuộc đẳng thức bị `fail` |
| `GET /documents/{id}/tables` | Danh sách bảng cấu trúc đã trích xuất (`grid`, `engine`, `unit`, `warnings`) |
| `POST /compare` | So sánh trực tiếp một chỉ tiêu giữa hai báo cáo (hỗ trợ ánh xạ chéo TT200 ↔ TT99) bằng `Decimal` |
| `GET /documents/{id}/export` | Tải JSON phân tích, rút gọn trường đường dẫn nguồn |
| `GET /documents/{id}/graph` | Graph theo báo cáo; `limit` tối đa 1.000 node |
| `GET /documents/{id}/file` | Tài liệu gốc đã lưu |
| `GET /documents/{id}/pages/{page}` | Ảnh PNG của trang PDF; hỗ trợ `fact_id` (tô cam cấp ô) hoặc `chunk_id` |
| `POST /ask` | `question`, `document_id`, `top_k` (1–20); `use_llm` gọi Colab GPU nếu đã cấu hình |
| `POST /calculate` | `operation`: `growth`, `difference`, `ratio`; hai fact ID |
| `GET /graph` | Graph toàn kho, giới hạn mặc định 500 |

Ví dụ PowerShell khi đã nạp ít nhất một báo cáo (chọn đúng ID trước khi hỏi):

```powershell
$reports = @(Invoke-RestMethod http://127.0.0.1:8000/documents)
$reports | Format-Table id, name, ticker, year
$reportId = Read-Host 'Nhập id báo cáo trong danh sách'
$body = @{
    question = 'Doanh thu thuần trong báo cáo là bao nhiêu?'
    document_id = $reportId
    top_k = 5
    use_llm = $false
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

CLI dành cho demo/nạp dữ liệu ngoài giao diện. Dừng web trước khi nạp bằng CLI để tránh
hai tiến trình ghi cùng kho; khởi động lại web sau đó để đọc chỉ mục mới.

```powershell
.\.venv\Scripts\python.exe -m financial_rag.cli demo
.\.venv\Scripts\python.exe -m financial_rag.cli ask "Doanh thu thuần năm 2024 là bao nhiêu?"
# Thay đường dẫn dưới đây bằng tài liệu thật của bạn:
.\.venv\Scripts\python.exe -m financial_rag.cli ingest "C:\duong-dan\bao-cao.pdf" --ticker VNM --year 2026
```

CLI `ask` nhận `--document-id ID`. Nếu có nhiều báo cáo mà không chọn ID, hệ thống yêu cầu
chọn báo cáo; nếu chỉ có một báo cáo thì tự chọn. Demo là dữ liệu giả lập, không phải báo cáo thật;
dữ kiện regex trong TXT hiện chỉ hỗ trợ truy xuất đoạn, không tự được coi là fact bảng chuẩn.

## Cấu trúc dự án

```text
src/financial_rag/
  api.py, cli.py                 Web API và dòng lệnh
  app.html, dashboard.js, styles.css  Split-Pane UI, Graph Canvas, PDF Viewer & xác minh Fact
  ingestion.py                   Đọc tài liệu, OCR, layout và chia chunks
  financial_tables.py            Trích dòng bảng theo tọa độ và nối bảng đa trang
  ocr_recovery.py                Phục hồi OCR mã dòng
  ocr_backends.py, table_structure.py, table_facts.py, table_parsers.py  VietOCR/PP-OCRv5, SLANet_plus & parse OTSL/HTML
  layout_detector.py             Phát hiện vùng bảng/biểu đồ (Heuristic & YOLO ONNX)
  extraction.py, models.py       Trích facts và Pydantic schemas (tùy chọn TableCell.bbox)
  graph.py, neo4j_graph.py       Knowledge Graph (NetworkX / Neo4j)
  retrieval.py                   Hybrid Retrieval (TF-IDF + FTS + pgvector + Graph boost)
  sqlite_store.py, postgres_store.py  Lưu trữ SQLite FTS5 / PostgreSQL + pgvector HNSW
  chart_reader.py                Trích xuất số liệu từ vùng biểu đồ (vector & Colab VLM)
  colab_client.py                Client gọi Google Colab T4+ GPU API qua HTTPS
  answers.py, calculator.py      Hỏi số liệu tất định và phép tính Decimal
  quality.py, analytics.py       Kiểm tra kế toán và tổng quan
  service.py, config.py          Điều phối và cấu hình
  storage.py, jobs.py            Ghi JSON và tác vụ nền
scripts/                         Cài OCR, gán nhãn X-AnyLabeling/Label Studio/YOLO, Colab GPU server
colab_gpu_worker.ipynb           Notebook khởi chạy GPU Worker + Tunnel trên Google Colab T4+
tests/                           Kiểm thử tự động
samples/                         Báo cáo demo dạng text và PDF (kèm bảng và biểu đồ)
docs/                            Tài liệu kiến trúc, QA tất định, OCR, Antigravity, Gán nhãn DLA
data/uploads/                    Bản sao tài liệu người dùng, không đưa lên Git
data/processed/                  OCR cache, metadata báo cáo
data/index/                      financial.db (SQLite + FTS5), graph.json
data/raw/                        Dataset tải tùy chọn
start-local.ps1                  Lệnh khởi chạy nhanh ứng dụng cục bộ
```

## Dataset

Không cần tải dataset để upload và hỏi đáp PDF của bạn. Các nguồn sau được xem xét
cho nghiên cứu/mở rộng, **không có nghĩa model đã được huấn luyện hay benchmark trên chúng**:

| Dataset | Vai trò dự kiến |
|---|---|
| [AIGuruTinix/ViFinQA](https://huggingface.co/datasets/AIGuruTinix/ViFinQA) | Corpus báo cáo/QA tiếng Việt cho retrieval |
| [VietFinTabGroup/VietFinTab](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) | Nghiên cứu nhận dạng cấu trúc bảng |
| [ngnquan/ViFinTab](https://huggingface.co/datasets/ngnquan/ViFinTab) | Nghiên cứu table detection |
| [duykhangh/VNFinsQA](https://huggingface.co/datasets/duykhangh/VNFinsQA) | Đánh giá QA tiếng Việt |
| [dreamerdeo/finqa](https://huggingface.co/datasets/dreamerdeo/finqa) | Nghiên cứu suy luận số học tiếng Anh |

Xem [đánh giá dataset ban đầu](docs/DATASET_ASSESSMENT.md). Kiểm tra dataset card,
giấy phép và quyền sử dụng tài liệu gốc trước khi tải, phân phối hoặc dùng thương mại.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[datasets]"
.\.venv\Scripts\python.exe scripts/download_datasets.py --dataset vnfinsqa --limit 20
```

Script xuất JSONL vào `data/raw`; **chưa tự nạp JSONL vào graph hoặc huấn luyện model**.
`--limit` chỉ giới hạn số dòng xuất mỗi split, không bảo đảm giới hạn dung lượng tải:
`load_dataset` chạy trước bước chọn dòng. Riêng lựa chọn `finqa` hiện bật
`trust_remote_code`; cần xem mã dataset trước khi chạy.

## Kiểm thử

Cài extra cho bộ test; không yêu cầu API key, Ollama hoặc gọi dịch vụ trả phí:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
```

CI GitHub Actions dùng Python 3.11 với cùng lệnh kiểm thử/lint.
Bộ test không thay cho việc đánh giá độ chính xác trên nhiều loại báo cáo.

Đánh giá retrieval ablation & bộ kịch bản QA đa báo cáo (hỗ trợ `--synthetic` 100% offline):

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_retrieval_ablation.py --synthetic
.\.venv\Scripts\python.exe scripts\evaluate_suite.py --synthetic
```

Kiểm thử tùy chọn trên dữ liệu thật đã nạp; thay `$reportId` bằng ID từ `GET /documents`:

```powershell
# Chỉ dành cho đúng báo cáo VNM RIÊNG Q1/2026 dùng trong bộ hồi quy:
.\.venv\Scripts\python.exe scripts/evaluate_vnm.py --document-id $reportId
```

- `smoke_ollama.py` cũ đã ngừng dùng; hỏi đáp không còn gọi mô hình sinh.
- Bộ VNM có 18 tình huống cố định. Báo cáo từng kiểm tra có 55 trang, trích 44 dòng bảng chuẩn;
  PDF không đi kèm Git và không được script tự tải. Không dùng bộ này cho báo cáo khác.
- Đây là kiểm thử chọn lọc, không phải cam kết chính xác cho mọi số liệu hoặc mọi PDF.

## Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra/xử lý |
|---|---|
| Không có `py` / sai Python | Chạy `python --version`; cài Python 3.11 và mở lại terminal |
| Thiếu `financial_rag` / `uvicorn` | Đứng ở gốc repo, cài `-m pip install -e .` bằng `.venv\Scripts\python.exe` |
| Chặn `Activate.ps1` | Không cần activate; dùng trực tiếp `.venv\Scripts\python.exe` |
| Không có lệnh `ollama` | Không cần cài: hỏi đáp hiện không dùng Ollama |
| Cổng 8000 đang được dùng | Dùng server đang chạy hoặc Ctrl+C đúng terminal cũ; nếu đổi `--port 8001`, mở URL tương ứng |
| PDF scan không có nội dung | Bật OCR, kiểm tra hai file ngôn ngữ/đường dẫn trong `.env`, restart rồi nạp lại |
| Hỏi đáp chậm lúc OCR | Ingest giữ khóa kho dữ liệu; đợi hoàn tất rồi hỏi. Xem tiến độ qua `/jobs` |
| Chỉ có đoạn liên quan | Câu hỏi chưa thuộc bộ luật hoặc chưa có fact bảng chuẩn; không phải đã trả lời |
| Job `interrupted` sau restart | Nạp lại cùng tài liệu và metadata; OCR cache có thể được dùng lại, không tự resume |
| Thiếu số liệu cho kỳ hỏi | Chọn đúng báo cáo/kỳ/phạm vi; hệ thống không tự suy dữ liệu không có trong nguồn |

## Giới hạn và bảo vệ dữ liệu

- Chỉ triển khai local trên `127.0.0.1`, **chưa có xác thực người dùng**. Không mở trực tiếp
  ra Internet hoặc coi `--host 0.0.0.0` là cấu hình production.
- Dùng một tiến trình ghi dữ liệu; không CLI ingest song song với web hoặc chạy nhiều worker.
  JSON được thay thế nguyên tử từng file, nhưng không có transaction nhiều file.
  Nếu gián đoạn giữa các lần ghi, nạp lại báo cáo để tái tạo dữ liệu liên quan.
- Tối đa 8 tác vụ chờ/chạy; lịch sử giữ tối đa 200 bản ghi, `/jobs` trả 30 gần nhất.
  Job đang dở khi restart chuyển `interrupted`, không tự tiếp tục.
- Bảng khác bố cục, đơn vị trộn, ô gộp hoặc ảnh mờ có thể đọc sai/thiếu.
  Công thức khớp không có nghĩa OCR đúng hoặc báo cáo đã được kiểm toán.
- Calculator từ chối kỳ/phạm vi/đơn vị không tương thích, chia cho 0 và tăng trưởng với nền âm.
  Chưa hỗ trợ so sánh tự do nhiều báo cáo hoặc lập chương trình tài chính tổng quát.
- Không có LLM không đồng nghĩa luôn đúng: OCR, ánh xạ mã dòng và luật vẫn có thể sai.
  Chưa trả lời tự động về danh sách HĐQT, nguyên nhân hay suy luận mở; chỉ truy xuất đoạn liên quan.
- Dữ liệu và `.env` được gitignore nhưng vẫn tồn tại trên máy. Không commit PDF, OCR,
  export JSON hoặc khóa bí mật. Khi sao lưu, dừng tiến trình ghi và giữ cả cấu hình lẫn dữ liệu.
- Hỏi đáp không gửi dữ liệu đến LLM. Đưa tài liệu vào trợ lý AI của IDE là luồng khác;
  cần xem nơi dữ liệu được gửi trước khi sử dụng.

