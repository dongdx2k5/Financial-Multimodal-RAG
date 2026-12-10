import io
import json
from urllib.error import HTTPError, URLError

import pytest

from financial_rag.colab_client import (
    ColabGPUError,
    probe,
    remote_base,
    synthesize,
    validate_output,
)
from financial_rag.config import Settings
from financial_rag.models import Evidence
from financial_rag.service import FinancialRAGService


def test_service_uses_local_evidence_when_colab_unconfigured(tmp_path):
    service = FinancialRAGService(Settings(data_dir=tmp_path / "data", colab_gpu_url=None))
    path = tmp_path / "report.txt"
    path.write_text("Doanh thu năm 2024 đạt 100 tỷ đồng.", encoding="utf-8")
    service.ingest(path)
    result = service.ask("Doanh thu", use_llm=True)
    assert result.mode == "evidence" and "[1]" in result.answer
    assert result.answer_status == "evidence_only"
    assert any("COLAB_GPU_URL" in w for w in result.warnings)
    assert result.llm_model is None


def test_colab_grounded_synthesis_and_intent_fallback(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout):
        url = req.full_url
        assert req.get_header("Authorization") == "Bearer secret-tok"
        if url.endswith("/v1/qa/parse_intent"):
            return io.BytesIO(json.dumps({"statement": None, "metric_code": None}).encode())
        if url.endswith("/v1/qa/synthesize"):
            return io.BytesIO(
                json.dumps(
                    {
                        "answer": "Doanh thu năm 2024 đạt 100 tỷ đồng [1].",
                        "model": "Qwen2.5-VL-3B-Instruct",
                        "elapsed_seconds": 0.42,
                    }
                ).encode()
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("financial_rag.colab_client.urlopen", fake_urlopen)
    service = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            colab_gpu_url="https://demo-worker.trycloudflare.com",
            colab_api_token="secret-tok",
        )
    )
    path = tmp_path / "report.txt"
    path.write_text("Doanh thu năm 2024 đạt 100 tỷ đồng.", encoding="utf-8")
    service.ingest(path)
    result = service.ask("Tình hình doanh thu ra sao?", use_llm=True)
    assert result.mode == "llm"
    assert result.answer_status == "answered"
    assert result.llm_model == "Qwen2.5-VL-3B-Instruct"
    assert "[1]" in result.answer


@pytest.mark.parametrize(
    "error,expected",
    [
        (URLError("offline"), "Không kết nối"),
        (HTTPError("https://x.trycloudflare.com", 401, "unauth", {}, None), "COLAB_API_TOKEN"),
    ],
)
def test_unavailable_colab_gpu(monkeypatch, error, expected):
    monkeypatch.setattr("financial_rag.colab_client.urlopen", lambda *a, **k: (_ for _ in ()).throw(error))
    with pytest.raises(ColabGPUError, match=expected):
        synthesize(Settings(colab_gpu_url="https://x.trycloudflare.com"), "Question", "[1] Evidence")


def test_reject_insecure_remote_http_endpoint():
    with pytest.raises(ColabGPUError, match="HTTPS"):
        remote_base(Settings(colab_gpu_url="http://example.com"))
    assert remote_base(Settings(colab_gpu_url="http://127.0.0.1:8008")) == "http://127.0.0.1:8008"


@pytest.mark.parametrize(
    "output,valid",
    [
        ("Doanh thu 100 tỷ [1].", True),
        ("Doanh thu 999 tỷ [1].", False),
        ("Doanh thu 100 tỷ [2].", False),
        ("Doanh thu 100 tỷ.", False),
        ("Có doanh thu [1].\nDoanh thu 999 tỷ.", False),
    ],
)
def test_numeric_citation_guard(output, valid):
    evidence = [Evidence(chunk_id="a", source="a.txt", page=1, text="Doanh thu 100 tỷ", score=1)]
    assert (validate_output(output, evidence) is None) == valid


def test_causal_claim_not_proven_by_table():
    evidence = [
        Evidence(
            chunk_id="a", source="a.pdf", page=11, text="Dòng tiền kinh doanh (100) VND", score=1
        )
    ]
    assert validate_output(
        "Dòng tiền âm có thể do doanh thu không đủ bù chi phí [1].",
        evidence,
        "Tại sao dòng tiền âm?",
    )
    assert (
        validate_output(
            "Nguồn không giải thích nguyên nhân [1].", evidence, "Tại sao dòng tiền âm?"
        )
        is None
    )


def test_probe_unconfigured():
    status = probe(Settings(colab_gpu_url=None))
    assert not status["configured"]
    assert not status["ready"]


def test_colab_dense_embeddings_persisted_and_used_in_search(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout):
        assert req.full_url.endswith("/v1/embed")
        payload = json.loads(req.data.decode("utf-8"))
        texts = payload["texts"]
        vecs = []
        for t in texts:
            if "chuyển giao" in t.lower() or "rủi ro" in t.lower() or "kế toán" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        return io.BytesIO(json.dumps({"embeddings": vecs}).encode())

    monkeypatch.setattr("financial_rag.colab_client.urlopen", fake_urlopen)
    cfg = Settings(
        data_dir=tmp_path / "data",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_embeddings_enabled=True,
    )
    service = FinancialRAGService(cfg)
    p = tmp_path / "report.txt"
    p.write_text(
        "===== PAGE 1 =====\nBáo cáo tài chính tổng quát.\n"
        "===== PAGE 2 =====\nChính sách ghi nhận khi chuyển giao rủi ro và lợi ích.",
        encoding="utf-8",
    )
    stats = service.ingest(p, ticker="ABC", year=2026)
    assert stats["chunks"] == 2
    assert len(service.retriever.embeddings) == 2

    reloaded = FinancialRAGService(cfg)
    assert len(reloaded.retriever.embeddings) == 2
    hits = reloaded.retriever.search("nguyên tắc kế toán", top_k=2, document_id=stats["document_id"])
    assert hits and hits[0].page == 2


def test_colab_ocr_enabled_falls_back_to_tesseract_even_when_backend_tesseract(monkeypatch):
    import pymupdf

    from financial_rag.ingestion import DocumentLoader

    cfg = Settings(
        ocr_enabled=True,
        ocr_backend="tesseract",
        colab_ocr_enabled=True,
        colab_gpu_url="https://demo.trycloudflare.com",
        ocr_fallback_to_tesseract=True,
    )
    loader = DocumentLoader(
        ocr_enabled=True,
        ocr_backend="tesseract",
        fallback_to_tesseract=True,
        colab_settings=cfg,
    )
    monkeypatch.setattr(
        loader, "_colab_gpu_ocr", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
    )
    monkeypatch.setattr(
        loader, "_tesseract", lambda page: ("Tesseract fallback OK", [[10, 10, 80, 25, "OK", 0, 0, 0]])
    )
    with pymupdf.open() as pdf:
        content, cacheable = loader._extract_page(pdf.new_page())
    assert content.ocr_engine == "tesseract"
    assert any("dự phòng" in w for w in content.warnings)
    assert not cacheable


def test_colab_page_parse_caches_pages_and_pipelines_multipage(tmp_path, monkeypatch):
    import pymupdf

    from financial_rag.ingestion import DocumentLoader

    pdf_path = tmp_path / "scan3.pdf"
    with pymupdf.open() as pdf:
        for _ in range(3):
            pdf.new_page(width=600, height=800)
        pdf.save(pdf_path)

    calls = []
    dpi_scale = 200.0 / 72.0

    def fake_parse_page(_settings, img_bytes, *, dpi=200):
        # Verify JPEG payload is sent and record call count.
        assert img_bytes[:2] == b"\xff\xd8"
        idx = len(calls) + 1
        calls.append(idx)
        return {
            "width": int(600 * dpi_scale),
            "height": int(800 * dpi_scale),
            "lines": [
                {
                    "text": f"Trang {idx} doanh thu",
                    "bbox": [40 * dpi_scale, 30 * dpi_scale, 240 * dpi_scale, 50 * dpi_scale],
                    "confidence": 0.95,
                }
            ],
            "tables": [],
            "charts": [],
            "structured_tables": [],
            "warnings": [],
        }

    monkeypatch.setattr("financial_rag.colab_client.parse_page_remote", fake_parse_page)
    cfg = Settings(
        _env_file=None,
        ocr_enabled=True,
        ocr_backend="colab_gpu",
        layout_backend="colab_gpu",
        table_backend="colab_gpu",
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_table_pipeline_enabled=True,
        colab_ocr_workers=2,
        chart_extraction_enabled=False,
    )
    loader = DocumentLoader(
        ocr_enabled=True,
        ocr_backend="colab_gpu",
        layout_backend="colab_gpu",
        table_backend="colab_gpu",
        colab_table_pipeline_enabled=True,
        chart_extraction_enabled=False,
        cache_dir=tmp_path / "ocr_cache",
        colab_settings=cfg,
    )
    progress_events = []
    doc1 = loader.load(pdf_path, progress=lambda done, total: progress_events.append((done, total)))
    assert len(calls) == 3
    assert len(doc1.pages) == 3
    assert progress_events == [(1, 3), (2, 3), (3, 3)]

    # Second load reuses cached OCR pages without remote calls.
    doc2 = loader.load(pdf_path)
    assert len(calls) == 3
    assert [p.text for p in doc2.pages] == [p.text for p in doc1.pages]


def test_colab_server_batches_vietocr_and_skips_rec_when_det_only_works(monkeypatch):
    import base64
    import sys
    from types import ModuleType

    import numpy as np

    from scripts import colab_gpu_server as server

    class _FakePILImage:
        def __init__(self, width=200, height=100):
            self.width = width
            self.height = height

        def convert(self, _mode):
            return self

        def crop(self, box):
            return _FakePILImage(max(1, box[2] - box[0]), max(1, box[3] - box[1]))

        def __array__(self, dtype=None):
            return np.zeros((self.height, self.width, 3), dtype=dtype or np.uint8)

    if "PIL" not in sys.modules:
        fake_pil = ModuleType("PIL")
        fake_image_mod = ModuleType("PIL.Image")
        fake_image_mod.open = lambda _bio: _FakePILImage()
        fake_pil.Image = fake_image_mod
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)
        b64 = base64.b64encode(b"fake-jpg").decode("ascii")
    else:
        import io

        from PIL import Image

        img = Image.new("RGB", (200, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    class FakeOCR:
        def __call__(self, _bgr, use_det=True, use_cls=True, use_rec=True):
            assert use_det and not use_cls and not use_rec
            return (
                [
                    [[10, 10], [80, 10], [80, 30], [10, 30]],
                    [[10, 40], [90, 40], [90, 60], [10, 60]],
                ],
                None,
            )

    batch_calls = []

    class FakePredictor:
        def predict_batch(self, crops):
            batch_calls.append(len(crops))
            return [f"line-{i}" for i in range(1, len(crops) + 1)]

        def predict(self, _crop):
            raise AssertionError("Should use predict_batch instead of per-line predict")

    monkeypatch.setitem(server._STATE, "ocr", FakeOCR())
    monkeypatch.setitem(server._STATE, "vietocr", FakePredictor())
    monkeypatch.setattr(server, "_get_doclayout", lambda: (_ for _ in ()).throw(RuntimeError("skip")))

    res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert batch_calls == [2]
    assert [line["text"] for line in res["lines"]] == ["line-1", "line-2"]
    assert res["ocr_engine"] == "vietocr+rapidocr"
