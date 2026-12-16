# Kiến Trúc Kỹ Thuật (Architecture & Schema)

Hệ thống `Multimodal RAG Financial` vận hành theo mô hình **Hybrid Local + Google Colab GPU**:
- **Máy Local**: Giữ toàn bộ Web UI Split-Pane, PDF gốc, kho lưu trữ (`SQLite + FTS5` hoặc `PostgreSQL + pgvector HNSW`), Knowledge Graph (`NetworkX` hoặc `Neo4j`), kiểm tra kế toán kép **Thông tư 200/2014 & Thông tư 99/2025** và bộ tính toán `Decimal` tất định.
- **Google Colab T4+ (tùy chọn)**: Xử lý các tác vụ GPU nặng qua HTTPS API (`scripts/colab_gpu_server.py`) gồm bóc bảng **`PaddleOCR-VL-1.8`** (thuần PyTorch `transformers` + parser OTSL/HTML, fallback `SLANet_plus`), `DocLayout-YOLO` + `RapidOCR` + `VietOCR`, VLM **`Qwen2.5-VL-3B-Instruct`** 4-bit (đọc biểu đồ ảnh, đối chiếu dòng lỗi VLM recovery, phân tích ý định câu hỏi, tổng hợp có trích dẫn) và Dense Embeddings **`BAAI/bge-m3`** FP16.

---

## 1. Triết Lý Thiết Kế: Deterministic Over Generative

1. **Dữ kiện số học phải có bằng chứng tọa độ nguồn**: Mỗi số trích xuất (`Fact`) gắn liền với trang PDF, tọa độ `bbox` (cấp dòng hoặc cấp ô khi align được), mã dòng kế toán, chuẩn kế toán (`tt99` / `tt200`) và giá trị gốc (`raw_value`).
2. **Không dùng LLM để tự tính toán hoặc bịa số**: Mọi phép tăng trưởng, chênh lệch và tỷ số được tính bằng `calculator.py` dùng chuẩn `Decimal`. Khi Colab GPU phân tích ý định (`/v1/qa/parse_intent`) hoặc gợi ý sửa lỗi OCR (`/v1/table/verify_rows`), kết quả luôn giữ nguyên `quality` an toàn và chỉ được tính/duyệt khi vượt kiểm tra tất định hoặc người dùng bấm duyệt tay.
3. **Hậu kiểm chống ảo giác & Từ chối khi thiếu bằng chứng**: Phản hồi tổng hợp từ Colab (`/v1/qa/synthesize`) bắt buộc qua `colab_client.validate_output` kiểm tra số liệu khớp nguyên văn và trích dẫn `[1]..[n]`.

---

## 2. Các Tầng Kiến Trúc

```text
[PDF / TXT / HTML / MD]
       │
       ▼
[Tầng Ingestion, Layout & Đọc Bảng (Local hoặc Colab GPU)]
       ├── PyMuPDF Text / Tesseract / VietOCR+PP-OCRv5 / Colab GPU OCR
       ├── Layout Detector (Heuristic, YOLO ONNX, hoặc DocLayout-YOLO trên Colab)
       ├── Table Engine: PaddleOCR-VL-1.8 (OTSL/HTML -> TableCell + line bbox align)
       │                 fallback SLANet_plus (+ cell-level VietOCR cho ô gộp cột)
       ├── Spatial Statement Extractor (nối bảng đa trang, tự nhận diện TT200 vs TT99)
       └── ChartReader (Vector heuristic hoặc Colab VLM Qwen2.5-VL)
       │
       ▼
[Tầng Kiểm Tra Chất Lượng & Human-in-the-loop]
       ├── Bộ luật nội bộ RULES_TT200 & RULES_TT99 (bổ sung mã 21 tùy chọn)
       ├── Đối chiếu chéo tiền đầu/cuối kỳ giữa LCTT và CĐKT
       └── Targeted VLM Recovery -> đề xuất suggested_value (không tự ghi đè verified)
       │
       ▼
[Tầng Lưu Trữ & Tri Thức]
       ├── Storage: FinancialSQLiteStore (FTS5 BM25) | FinancialPostgresStore (pgvector HNSW + unaccent)
       └── Graph: KnowledgeGraph (NetworkX) | Neo4jKnowledgeGraph (prefilter name_folded)
       │
       ▼
[Tầng Phân Tích, Hỏi Đáp & Split-Pane UI]
       ├── Deterministic QA (answers.py + Decimal calculator.py + so sánh liên chuẩn /compare)
       ├── Hybrid Retrieval (TF-IDF + Store FTS + Dense Embedding + Graph EXPLAINED_BY / SUB_ITEM_OF)
       └── Split-Pane Web Workspace (Chat, KPI, Structured Tables, duyệt VLM, Graph Canvas, Cell PDF Viewer)
```
