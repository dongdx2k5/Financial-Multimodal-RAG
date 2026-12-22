import io
import json
from urllib.error import HTTPError, URLError

import pytest

from financial_rag import colab_client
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


def test_colab_server_builds_offline_vietocr_config_and_caches_error(monkeypatch):
    import sys
    from types import ModuleType

    from scripts import colab_gpu_server as server

    cfg_tr = server._build_vietocr_config("vgg_transformer", "/tmp/w.pth", "cuda:0")
    assert cfg_tr["seq_modeling"] == "transformer"
    assert cfg_tr["transformer"]["num_encoder_layers"] == 6
    assert cfg_tr["transformer"]["dim_feedforward"] == 2048
    assert cfg_tr["cnn"]["pretrained"] is False
    assert set("ếạợỸ0123456789") <= set(cfg_tr["vocab"])

    cfg_sq = server._build_vietocr_config("vgg_seq2seq", "/tmp/s.pth", "cpu")
    assert cfg_sq["seq_modeling"] == "seq2seq"
    assert cfg_sq["transformer"]["encoder_hidden"] == 256

    fake_vietocr = ModuleType("vietocr")
    fake_tool = ModuleType("vietocr.tool")
    fake_pred_mod = ModuleType("vietocr.tool.predictor")
    fake_pred_mod.Predictor = lambda cfg: cfg
    fake_cfg_mod = ModuleType("vietocr.tool.config")
    fake_cfg_mod.Cfg = dict
    monkeypatch.setitem(sys.modules, "vietocr", fake_vietocr)
    monkeypatch.setitem(sys.modules, "vietocr.tool", fake_tool)
    monkeypatch.setitem(sys.modules, "vietocr.tool.predictor", fake_pred_mod)
    monkeypatch.setitem(sys.modules, "vietocr.tool.config", fake_cfg_mod)

    calls = 0

    def fake_resolve(_arch):
        nonlocal calls
        calls += 1
        raise RuntimeError("network blocked")

    monkeypatch.setitem(server._STATE, "vietocr", None)
    monkeypatch.setitem(server._STATE, "vietocr_error", None)
    monkeypatch.setattr(server, "_resolve_vietocr_weights", fake_resolve)

    with pytest.raises(RuntimeError, match="network blocked"):
        server._get_vietocr()
    # Second call uses cached error and does not retry downloads.
    with pytest.raises(RuntimeError, match="network blocked"):
        server._get_vietocr()
    assert calls == 1
    assert server.health()["models"]["vietocr_error"] == "RuntimeError: network blocked"


def test_colab_server_resolve_vietocr_weights_cache_gdown_and_ssl_fallback(tmp_path, monkeypatch):
    import ssl
    import sys
    from types import ModuleType

    from scripts import colab_gpu_server as server

    monkeypatch.setenv("COLAB_VIETOCR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("COLAB_VIETOCR_WEIGHTS", raising=False)
    monkeypatch.delenv("COLAB_VIETOCR_HF_REPO", raising=False)

    # 1. Existing cached weights are reused without downloading.
    cached = tmp_path / "vgg_transformer.pth"
    cached.write_bytes(b"x" * 1_100_000)
    assert server._resolve_vietocr_weights("vgg_transformer") == str(cached)
    cached.unlink()

    # 2. gdown downloads weights atomically when available.
    fake_gdown = ModuleType("gdown")

    def fake_gdown_dl(id, output, quiet=True):
        with open(output, "wb") as f:
            f.write(b"g" * 1_050_000)
        return output

    fake_gdown.download = fake_gdown_dl
    monkeypatch.setitem(sys.modules, "gdown", fake_gdown)
    assert server._resolve_vietocr_weights("vgg_transformer") == str(cached)
    cached.unlink()

    # 3. When gdown fails (including custom FileURLRetrievalError) and vocr.vn has expired SSL,
    # falls back to vocr.vn and retries with unverified SSL context.
    class FakeFileURLRetrievalError(Exception):
        pass

    def fail_gdown(id, output, quiet=True):
        raise FakeFileURLRetrievalError("Cannot retrieve the public link of the file")

    fake_gdown.download = fail_gdown
    ssl_attempts: list[object | None] = []

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._bio = io.BytesIO(payload)

        def read(self, n=-1):
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=120, context=None):
        ssl_attempts.append(context)
        if context is None:
            raise URLError(ssl.SSLCertVerificationError("certificate has expired"))
        return _FakeResp(b"v" * 1_050_000)

    monkeypatch.setattr(server.urllib.request, "urlopen", fake_urlopen)
    resolved = server._resolve_vietocr_weights("vgg_transformer")
    assert resolved == str(cached)
    assert len(ssl_attempts) == 2
    assert ssl_attempts[0] is None and ssl_attempts[1] is not None


def test_colab_server_rapidocr_cpu_fallback_and_client_http_detail(monkeypatch):
    import base64

    from scripts import colab_gpu_server as server

    class _FakePILImage:
        width = 200
        height = 100

        def convert(self, _mode):
            return self

        def __array__(self, dtype=None):
            import numpy as np

            return np.zeros((self.height, self.width, 3), dtype=dtype or np.uint8)

    import sys
    from types import ModuleType

    if "PIL" not in sys.modules:
        fake_pil = ModuleType("PIL")
        fake_image_mod = ModuleType("PIL.Image")
        fake_image_mod.open = lambda _bio: _FakePILImage()
        fake_pil.Image = fake_image_mod
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)
        b64 = base64.b64encode(b"fake").decode("ascii")
    else:
        from PIL import Image

        img = Image.new("RGB", (200, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    class BrokenGPUOCR:
        def __call__(self, _bgr, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    class HealthyCPUOCR:
        def __call__(self, _bgr, **_kwargs):
            return ([[[[10, 10], [80, 10], [80, 30], [10, 30]], "Doanh thu", 0.99]], None)

    monkeypatch.setitem(server._STATE, "ocr", BrokenGPUOCR())
    monkeypatch.setitem(server._STATE, "vietocr", None)
    monkeypatch.setitem(server._STATE, "vietocr_error", "skip")
    monkeypatch.setattr(server, "_get_doclayout", lambda: (_ for _ in ()).throw(RuntimeError("skip")))
    monkeypatch.setattr(
        server,
        "_get_rapidocr",
        lambda *, force_cpu=False: HealthyCPUOCR() if force_cpu else BrokenGPUOCR(),
    )

    ocr_res = server.remote_ocr(server.ImageRequest(image_base64=b64))
    assert len(ocr_res["lines"]) == 1 and ocr_res["lines"][0]["text"] == "Doanh thu"

    parse_res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert parse_res["lines"][0]["text"] == "Doanh thu"
    monkeypatch.setitem(server._STATE, "vietocr_error", None)

    err = HTTPError(
        "https://x.trycloudflare.com/v1/page/parse",
        500,
        "Internal Server Error",
        {},
        io.BytesIO(json.dumps({"detail": "RuntimeError: ORT CUDA failed"}).encode("utf-8")),
    )
    monkeypatch.setattr("financial_rag.colab_client.urlopen", lambda *a, **k: (_ for _ in ()).throw(err))
    with pytest.raises(ColabGPUError, match="ORT CUDA failed"):
        synthesize(Settings(colab_gpu_url="https://x.trycloudflare.com"), "Q", "[1] Evidence")


def test_comma_citations_and_server_page_ref_normalization():
    import scripts.colab_gpu_server as server

    evidence = [
        Evidence(chunk_id="a", source="a.pdf", page=7, text="Tài sản ngắn hạn 360.335.573.840 VND", score=1),
        Evidence(chunk_id="b", source="a.pdf", page=8, text="Vốn chủ sở hữu 681.060.484.985 VND", score=1),
    ]
    assert (
        validate_output(
            "Tài sản ngắn hạn 360.335.573.840 VND và VCSH 681.060.484.985 VND [1, 2].",
            evidence,
        )
        is None
    )
    assert (
        validate_output("Tài sản ngắn hạn 999 VND [1, 2].", evidence)
        is not None
    )

    evidence_text = "[1] Trang 7: | TÀI SẢN |\n\n[2] Trang 8: | NGUỒN VỐN |"
    raw = "Tài sản ngắn hạn 360.335.573.840 VND [Trang 7].\nVốn chủ sở hữu 681.060.484.985 VND [1, 2]."
    normalized = server._normalize_synthesis_citations(raw, evidence_text)
    assert "[1]." in normalized
    assert "[1] [2]." in normalized
    assert validate_output(normalized, evidence) is None


def test_multiline_validation_focused_evidence_and_citation_retry(tmp_path, monkeypatch):
    from financial_rag.models import Chunk
    from financial_rag.service import _focus_evidence_text

    evidence = [
        Evidence(chunk_id="a", source="a.pdf", page=3, text="TOTAL RESOURCES 522,213,704,761 VND", score=1),
    ]
    multiline = "Tổng tài sản là:\n522,213,704,761 VND [1]."
    assert validate_output(multiline, evidence) is None

    noisy = "\n".join(
        [
            "Digitally signed by Nguyen Van A",
            "Address: 123 Example Street",
            *([f"Filler line {i}" for i in range(40)]),
            "TOTAL RESOURCES 440 522,213,704,761 570,065,623,278",
        ]
    )
    focused = _focus_evidence_text("Tổng tài sản là bao nhiêu", noisy, max_chars=250)
    assert "522,213,704,761" in focused
    assert "Digitally signed" not in focused

    svc = FinancialRAGService(
        Settings(data_dir=tmp_path / "data", ocr_enabled=False, colab_gpu_url="https://x.trycloudflare.com")
    )
    svc.retriever.upsert(
        [
            Chunk(
                id="c1",
                document_id="doc1",
                source="doc1.pdf",
                page=3,
                text="TOTAL RESOURCES 522,213,704,761 VND",
            )
        ]
    )
    calls = []

    def fake_synthesize(settings, question, evidence_text):
        calls.append(question)
        if len(calls) == 1:
            return "Tổng tài sản là 522,213,704,761 VND.", "Qwen2.5-VL", 0.2
        return "Tổng tài sản là 522,213,704,761 VND [1].", "Qwen2.5-VL", 0.2

    monkeypatch.setattr("financial_rag.colab_client.parse_intent", lambda *a, **k: {})
    monkeypatch.setattr("financial_rag.colab_client.synthesize", fake_synthesize)
    res = svc.ask("Tổng tài sản là bao nhiêu?", document_id="doc1", use_llm=True)
    assert len(calls) == 2
    assert res.mode == "llm"
    assert "[1]." in res.answer


def test_targeted_vlm_recovery_suggests_only_failed_rows_without_overwriting_values(
    tmp_path, monkeypatch
):
    import pymupdf

    from financial_rag.models import FinancialFact
    from financial_rag.ocr_recovery import suggest_vlm_recovery_for_failed_checks
    from financial_rag.quality import check_facts

    pdf_path = tmp_path / "stmt.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((60, 200), "Doanh thu thuan 10 100")
        page.insert_text((60, 230), "Gia von hang ban 11 40")
        page.insert_text((60, 260), "Loi nhuan gop 20 60")
        pdf.save(pdf_path)

    facts = [
        FinancialFact(
            id="f10",
            document_id="doc-rec",
            chunk_id="c10",
            source=str(pdf_path),
            page=1,
            metric="Doanh thu thuần",
            metric_code="10",
            statement="income",
            value=100.0,
            raw_value="100",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            bbox=[50.0, 185.0, 450.0, 205.0],
            confidence=0.7,
        ),
        FinancialFact(
            id="f11",
            document_id="doc-rec",
            chunk_id="c11",
            source=str(pdf_path),
            page=1,
            metric="Giá vốn hàng bán",
            metric_code="11",
            statement="income",
            value=40.0,
            raw_value="40",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            bbox=[50.0, 215.0, 450.0, 235.0],
            confidence=0.7,
        ),
        FinancialFact(
            id="f20",
            document_id="doc-rec",
            chunk_id="c20",
            source=str(pdf_path),
            page=1,
            metric="Lợi nhuận gộp",
            metric_code="20",
            statement="income",
            value=50.0,  # Misread OCR value (true is 60)
            raw_value="50",
            unit="VND",
            period=2026,
            period_label="2026-Q1",
            period_kind="quarter",
            scope="separate",
            bbox=[50.0, 245.0, 450.0, 265.0],
            confidence=0.7,
        ),
        FinancialFact(
            id="f280",
            document_id="doc-rec",
            chunk_id="c280",
            source=str(pdf_path),
            page=1,
            metric="Tổng tài sản",
            metric_code="280",
            statement="balance",
            value=500.0,
            raw_value="500",
            unit="VND",
            period=2026,
            period_label="2026-03-31",
            period_kind="instant",
            scope="separate",
            bbox=[50.0, 400.0, 450.0, 420.0],
            confidence=0.7,
        ),
        FinancialFact(
            id="f440",
            document_id="doc-rec",
            chunk_id="c440",
            source=str(pdf_path),
            page=1,
            metric="Tổng nguồn vốn",
            metric_code="440",
            statement="balance",
            value=500.0,
            raw_value="500",
            unit="VND",
            period=2026,
            period_label="2026-03-31",
            period_kind="instant",
            scope="separate",
            bbox=[50.0, 430.0, 450.0, 450.0],
            confidence=0.7,
        ),
    ]
    checks = check_facts(facts, accounting_standard="tt99")
    assert any(c["status"] == "fail" and c["target_code"] == "20" for c in checks)
    assert any(c["status"] == "pass" and c["target_code"] == "280" for c in checks)

    sent_payloads = []

    def fake_urlopen(req, timeout):
        assert req.full_url.endswith("/v1/table/verify_rows")
        assert req.get_header("Authorization") == "Bearer tok"
        payload = json.loads(req.data.decode("utf-8"))
        sent_payloads.append(payload)
        return io.BytesIO(
            json.dumps(
                {
                    "items": [
                        {"metric_code": "10", "period_label": "2026-Q1", "raw_value": "100", "value": 100},
                        {"metric_code": "11", "period_label": "2026-Q1", "raw_value": "40", "value": 40},
                        {"metric_code": "20", "period_label": "2026-Q1", "raw_value": "60", "value": 60},
                    ]
                }
            ).encode()
        )

    monkeypatch.setattr("financial_rag.colab_client.urlopen", fake_urlopen)
    cfg = Settings(
        _env_file=None,
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_api_token="tok",
    )
    suggestions, warnings = suggest_vlm_recovery_for_failed_checks(pdf_path, facts, checks, cfg)
    assert not warnings
    assert len(sent_payloads) == 1
    sent_codes = {r["metric_code"] for r in sent_payloads[0]["rows"]}
    # Only failed income rows are sent; passing balance rows (280, 440) are excluded.
    assert sent_codes == {"10", "11", "20"}

    # Only differing value (f20: 50 -> 60) gets a suggestion; f20.value & quality stay untouched!
    assert list(suggestions) == ["f20"]
    f20 = next(f for f in facts if f.id == "f20")
    assert f20.value == 50.0
    assert f20.raw_value == "50"
    assert f20.quality == "needs_review"
    assert f20.suggested_value == 60.0
    assert f20.suggested_raw_value == "60"
    assert "Colab VLM" in (f20.suggestion_note or "")


def test_colab_server_verify_table_rows_endpoint(monkeypatch):
    import base64
    import sys
    from types import ModuleType

    from scripts import colab_gpu_server as server

    class _FakePILImage:
        width = 200
        height = 100

        def convert(self, _mode):
            return self

    if "PIL" not in sys.modules:
        fake_pil = ModuleType("PIL")
        fake_image_mod = ModuleType("PIL.Image")
        fake_image_mod.open = lambda _bio: _FakePILImage()
        fake_pil.Image = fake_image_mod
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)
        b64 = base64.b64encode(b"fake-jpg").decode("ascii")
    else:
        from PIL import Image

        img = Image.new("RGB", (200, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    monkeypatch.setattr(
        server,
        "_run_vlm",
        lambda _msgs, **_kwargs: json.dumps(
            {
                "items": [
                    {
                        "metric_code": "20",
                        "period_label": "2026-Q1",
                        "raw_value": "60",
                        "value": 60,
                        "confidence_note": "Rõ nét",
                    }
                ]
            }
        ),
    )
    res = server.verify_table_rows(
        server.TableVerifyRowsRequest(
            image_base64=b64,
            statement="income",
            rows=[
                server.TargetRowSpec(
                    metric_code="20",
                    metric="Lợi nhuận gộp",
                    period_label="2026-Q1",
                    current_raw_value="50",
                )
            ],
        )
    )
    assert len(res["items"]) == 1
    assert res["items"][0]["raw_value"] == "60"
    assert res["items"][0]["value"] == 60


def test_colab_lock_timeout_waits_for_concurrent_call_and_server_prompt_forbids_rounding(
    monkeypatch,
):
    import threading
    import time

    from financial_rag import colab_client
    from scripts import colab_gpu_server as server

    captured_messages = []

    def fake_run_vlm(messages, **_kwargs):
        captured_messages.append(messages)
        return "Doanh thu thuần là 13.217.639.635.987 VND [1]."

    monkeypatch.setattr(server, "_run_vlm", fake_run_vlm)
    monkeypatch.setattr(
        server,
        "_run_qa_llm",
        lambda messages, **_kwargs: (fake_run_vlm(messages), "Qwen/Qwen2.5-7B-Instruct"),
    )
    server_res = server.synthesize(
        server.SynthesizeRequest(
            question="Doanh thu thuần?",
            evidence="[1] Trang 10: Doanh thu thuần 13.217.639.635.987 VND",
        )
    )
    assert "13.217.639.635.987" in server_res["answer"]
    sys_prompt = captured_messages[0][0]["content"]
    assert "NGUYÊN VĂN" in sys_prompt
    assert "13.217.639.635.987" in sys_prompt

    monkeypatch.setattr(
        colab_client,
        "urlopen",
        lambda *a, **k: io.BytesIO(
            json.dumps({"answer": "Doanh thu 100 VND [1].", "model": "qwen", "elapsed_seconds": 0.1}).encode()
        ),
    )

    colab_client._generation_lock.acquire()
    release_timer = threading.Timer(0.06, colab_client._generation_lock.release)
    release_timer.start()
    try:
        t0 = time.perf_counter()
        ans, model, _ = synthesize(
            Settings(_env_file=None, colab_gpu_url="https://demo.trycloudflare.com", colab_lock_timeout=0.5),
            "Doanh thu?",
            "[1] Doanh thu 100 VND",
        )
        elapsed = time.perf_counter() - t0
        assert ans == "Doanh thu 100 VND [1]."
        assert model == "qwen"
        assert elapsed >= 0.04
    finally:
        release_timer.cancel()
        if colab_client._generation_lock.locked():
            colab_client._generation_lock.release()


def test_colab_paddleocr_vl_table_parse_fp16_vram_budget_and_fallback(monkeypatch):
    import base64
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    from scripts import colab_gpu_server as server

    class _FakePILImage:
        def __init__(self, width=400, height=300):
            self.width = width
            self.height = height

        def convert(self, _mode):
            return self

        def crop(self, box):
            return _FakePILImage(max(1, box[2] - box[0]), max(1, box[3] - box[1]))

        def resize(self, size, *_args):
            return _FakePILImage(size[0], size[1])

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
        from PIL import Image

        img = Image.new("RGB", (400, 300), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Reset cached model state safely for this test.
    for slot in ("vlm", "processor", "paddle_vl", "paddle_processor", "embedder", "doclayout", "slanet"):
        monkeypatch.setitem(server._STATE, slot, None)
    monkeypatch.setenv("COLAB_TABLE_ENGINE", "paddleocr_vl")
    monkeypatch.setenv("COLAB_OFFLOAD_IDLE_MODELS", "true")

    # 1. Verify _get_paddle_vl uses fp16 + sdpa->eager fallback + VRAM eviction of idle Qwen VLM.
    class _FakeTensor:
        def __init__(self, shape=(1, 4), floating=False):
            self.shape = shape
            self._floating = floating
            self.moved_dtype = None

        def is_floating_point(self):
            return self._floating

        def to(self, *args, **kwargs):
            self.moved_dtype = kwargs.get("dtype")
            return self

        def __getitem__(self, item):
            if isinstance(item, slice):
                return _FakeTensor((max(1, self.shape[0]),), self._floating)
            return self

    class _FakeBatch(dict):
        def to(self, *_args, **_kwargs):
            return self

    loaded_calls = []

    class _FakePaddleModel:
        device = "cuda:0"
        dtype = "float16"

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def generate(self, **_kwargs):
            return [_FakeTensor((1, 10))]

    class _FakePaddleProcessor:
        def apply_chat_template(self, _msgs, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return "<prompt>"

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            return _FakeBatch(
                {
                    "input_ids": _FakeTensor((1, 4), floating=False),
                    "pixel_values": _FakeTensor((1, 3, 28, 28), floating=True),
                }
            )

        def decode(self, _ids, skip_special_tokens=True):
            assert skip_special_tokens is False
            return (
                "<otsl>"
                "<fcel>Chỉ tiêu<fcel>Kỳ báo cáo<lcel><nl>"
                "<ucel><fcel>2026<fcel>2025<nl>"
                "<fcel>Doanh thu thuần<fcel>1.500<fcel>1.200<nl>"
                "</otsl><|im_end|>"
            )

    def fake_from_pretrained(_model_id, **kwargs):
        loaded_calls.append(kwargs)
        if kwargs.get("attn_implementation") == "sdpa":
            raise ValueError("sdpa unsupported on test GPU")
        assert kwargs.get("attn_implementation") == "eager"
        assert kwargs.get("torch_dtype") == "float16"
        return _FakePaddleModel()

    class _CtxNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.inference_mode = lambda: _CtxNoGrad()
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: _FakePaddleProcessor()
    )
    fake_transformers.AutoModelForImageTextToText = SimpleNamespace(
        from_pretrained=fake_from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    fake_st_calls = []

    class _FakeST:
        def __init__(self, model_id, **kwargs):
            fake_st_calls.append((model_id, kwargs))

        def half(self):
            return self

    fake_st_mod = ModuleType("sentence_transformers")
    fake_st_mod.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    # Simulate tight VRAM (2.0 GB free) with idle Qwen VLM loaded -> should evict Qwen before loading PaddleOCR-VL!
    gpu_state = {"free_gb": 14.0}
    monkeypatch.setattr(
        server,
        "_gpu_info",
        lambda: {
            "available": True,
            "name": "Tesla T4",
            "vram_free_gb": gpu_state["free_gb"],
            "vram_total_gb": 15.0,
        },
    )

    emb = server._get_embedder()
    assert emb is not None
    assert fake_st_calls[0][1]["model_kwargs"] == {"torch_dtype": "float16"}

    monkeypatch.setitem(server._STATE, "vlm", object())
    monkeypatch.setitem(server._STATE, "processor", object())
    gpu_state["free_gb"] = 2.0

    class _FakeDetBoxes:
        xyxy = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([[20.0, 40.0, 380.0, 220.0]])))
        cls = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([5])))

        def __len__(self):
            return 1

    class _FakeDocLayout:
        def predict(self, *_args, **_kwargs):
            return [SimpleNamespace(names={5: "table", 3: "figure"}, boxes=_FakeDetBoxes())]

    class _FakeOCRDet:
        def __call__(self, _bgr, **_kwargs):
            return ([[[30, 50], [150, 50], [150, 75], [30, 75]]], None)

    class _FakeVietOCR:
        def predict_batch(self, crops):
            return ["Doanh thu thuần" for _ in crops]

    monkeypatch.setattr(server, "_get_doclayout", lambda: _FakeDocLayout())
    monkeypatch.setitem(server._STATE, "ocr", _FakeOCRDet())
    monkeypatch.setitem(server._STATE, "vietocr", _FakeVietOCR())

    res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert server._STATE["vlm"] is None  # Idle Qwen VLM was evicted to protect T4 VRAM
    assert server._STATE["paddle_vl"] is not None
    assert len(loaded_calls) == 2  # tried sdpa then fell back cleanly to eager

    assert len(res["structured_tables"]) == 1
    st = res["structured_tables"][0]
    assert st["engine"] == "paddleocr_vl_1.8"
    by_pos = {(c["row"], c["col"]): c for c in st["cells"]}
    assert by_pos[(0, 0)]["row_span"] == 2
    assert by_pos[(0, 1)]["col_span"] == 2
    assert by_pos[(2, 0)]["text"] == "Doanh thu thuần"
    # Unique in-table text match attached OCR bbox to "Doanh thu thuần", while others stay None
    assert by_pos[(2, 0)]["bbox"] == [30.0, 50.0, 150.0, 75.0]
    assert by_pos[(2, 1)]["bbox"] is None

    h = server.health()
    assert h["table_engine"] == "paddleocr_vl"
    assert h["models"]["paddle_vl"] == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert h["models"]["paddle_vl_loaded"] is True

    # 2. If PaddleOCR-VL raises error, /v1/page/parse safely falls back to SLANet_plus with warning.
    monkeypatch.setattr(
        server, "_run_paddle_vl_table", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("OOM"))
    )

    class _FakeSLANet:
        def __call__(self, _bgr):
            return SimpleNamespace(
                cell_bboxes=[[[5, 5, 160, 40], [160, 5, 340, 40]]],
                logic_points=[[[0, 0, 0, 0], [0, 0, 1, 1]]],
            )

    monkeypatch.setitem(server._STATE, "slanet", _FakeSLANet())
    fallback_res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert fallback_res["structured_tables"][0]["engine"] == "slanet_plus"
    assert any("fallback sang SLANet_plus" in w for w in fallback_res["warnings"])

    # 3. Verify valid notebook JSON after Phase B edits.
    from pathlib import Path

    nb_path = Path(__file__).resolve().parents[1] / "colab_gpu_worker.ipynb"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_lines = [
        ln
        for cell in nb_data["cells"]
        if cell.get("cell_type") == "code"
        for ln in "".join(cell.get("source", [])).splitlines()
        if not ln.lstrip().startswith("#")
    ]
    code_src = "\n".join(code_lines)
    assert "PaddlePaddle/PaddleOCR-VL-1.8" in code_src
    assert "paddlepaddle-gpu" not in code_src.lower()
    assert "paddlepaddle/" in code_src.lower()
    assert '"paddleocr"' not in code_src.lower()


def test_colab_reranker_endpoint_and_client_fallback(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from scripts import colab_gpu_server as server

    monkeypatch.setenv("COLAB_API_TOKEN", "")
    monkeypatch.setattr(server, "API_TOKEN", "")
    monkeypatch.setattr(server, "_STATE", {**server._STATE, "reranker": None})
    monkeypatch.setattr(server, "_gpu_info", lambda: {"available": False, "name": "CPU"})

    fake_st = ModuleType("sentence_transformers")

    class _FakeCrossEncoder:
        def __init__(self, model_id, device="cpu", **_kwargs):
            self.model_id = model_id
            self.device = device

        def predict(self, pairs, batch_size=16):
            assert batch_size == 16
            return [0.1 if "rác" in p else 0.92 for _, p in pairs]

    fake_st.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    res = server.rerank(
        server.RerankRequest(
            query="Doanh thu thuần",
            passages=["Trang rác mục lục", "Doanh thu thuần năm 2025 đạt 500 tỷ"],
            top_n=2,
        )
    )
    assert res["ranked_indices"] == [1, 0]
    assert res["scores"] == [0.1, 0.92]
    assert server.health()["models"]["reranker_loaded"] is True
    assert server.rerank(server.RerankRequest(query="x", passages=[]))["ranked_indices"] == []

    settings = Settings(
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_rerank_enabled=True,
        colab_rerank_candidates=10,
    )
    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda _s, path, _body: (
            {"scores": [0.15, 0.95], "ranked_indices": [1, 0], "model": "BAAI/bge-reranker-v2-m3"}
            if path == "/v1/rerank"
            else {}
        ),
    )
    ranked = colab_client.rerank_passages(settings, "Hàng tồn kho", ["chunk A", "chunk B"], top_n=2)
    assert ranked == [(1, 0.95), (0, 0.15)]

    from financial_rag.graph import KnowledgeGraph
    from financial_rag.models import Chunk
    from financial_rag.retrieval import HybridRetriever

    graph = KnowledgeGraph(tmp_path / "g.json")
    retriever = HybridRetriever(tmp_path / "chunks.json", graph, colab_settings=settings)
    retriever.upsert(
        [
            Chunk(
                id="c1",
                document_id="d1",
                source="d1.pdf",
                page=1,
                text="Hàng tồn kho mục lục tham khảo hàng tồn kho",
            ),
            Chunk(
                id="c2",
                document_id="d1",
                source="d1.pdf",
                page=12,
                text="Chi tiết hàng tồn kho cuối kỳ đạt 120 tỷ VND",
            ),
        ]
    )
    hits = retriever.search("Hàng tồn kho", top_k=2, document_id="d1")
    assert hits[0].chunk_id == "c2"

    # When Colab reranker fails, HybridRetriever safely falls back to local hybrid ranking.
    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda *_a, **_k: (_ for _ in ()).throw(colab_client.ColabGPUError("rerank busy")),
    )
    warns: list[str] = []
    fallback_hits = retriever.search("Hàng tồn kho", top_k=2, document_id="d1", rerank_warnings=warns)
    assert len(fallback_hits) == 2
    assert len(warns) == 1

    # Verify service.ask triggers rerank cleanly when colab_rerank_enabled=True without holding lock.
    from financial_rag.models import Chunk as ChunkModel

    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "svc",
            colab_gpu_url="https://demo.trycloudflare.com",
            colab_rerank_enabled=True,
            colab_rerank_candidates=10,
        )
    )
    c_toc = ChunkModel(
        id="doc-r-c1",
        document_id="rerank-doc",
        source="r.pdf",
        page=1,
        text="Thuyết minh V.10 Hàng tồn kho tham khảo trang sau",
    )
    c_note = ChunkModel(
        id="doc-r-c2",
        document_id="rerank-doc",
        source="r.pdf",
        page=5,
        text="Thuyết minh V.10 Hàng tồn kho gồm sữa bột và đường kính trắng",
    )
    svc.retriever.upsert([c_toc, c_note])
    seen_calls: list[str] = []

    import threading

    def _mock_post(_s, path, _body):
        seen_calls.append(path)
        can_acquire = False

        def _probe_lock():
            nonlocal can_acquire
            got = svc.lock.acquire(blocking=False)
            if got:
                can_acquire = True
                svc.lock.release()

        t = threading.Thread(target=_probe_lock)
        t.start()
        t.join(timeout=2.0)
        assert can_acquire  # Must not hold service lock during Colab HTTP calls
        if path == "/v1/rerank":
            passages = _body["passages"]
            scores = [0.96 if "sữa bột" in p else 0.12 for p in passages]
            ranked_indices = sorted(range(len(scores)), key=lambda i: -scores[i])
            return {
                "scores": scores,
                "ranked_indices": ranked_indices,
                "model": "BAAI/bge-reranker-v2-m3",
            }
        return {}

    monkeypatch.setattr(colab_client, "_post_json", _mock_post)
    ans = svc.ask("Thuyết minh V.10 gồm những gì", document_id="rerank-doc", use_llm=False)
    assert "/v1/rerank" in seen_calls
    assert ans.evidence and ans.evidence[0].page == 5


def test_validate_output_causal_prose_and_computed_numbers():
    table_ev = Evidence(
        chunk_id="tbl-1",
        source="bctc.pdf",
        page=5,
        text="Doanh thu thuần  10  880.000.000  1.000.000.000",
        score=0.9,
    )
    prose_ev = Evidence(
        chunk_id="note-1",
        source="bctc.pdf",
        page=22,
        text="Thuyết minh VI.1: Doanh thu giảm do sản lượng xuất khẩu sụt giảm 12% trong quý.",
        score=0.85,
        extraction_method="text",
    )
    # 1. Pure table evidence still blocks causal explanation.
    assert validate_output(
        "Doanh thu giảm là do nhu cầu tiêu dùng yếu [1].",
        [table_ev],
        "Tại sao doanh thu giảm?",
    ) is not None

    # 2. Citing real explanatory prose chunk with matching numbers is accepted (None).
    assert (
        validate_output(
            "Doanh thu giảm do sản lượng xuất khẩu sụt giảm 12% [2].",
            [table_ev, prose_ev],
            "Tại sao doanh thu giảm?",
        )
        is None
    )

    # 3. Citing only the table [1] or omitting [i] on causal line is still rejected.
    assert (
        validate_output(
            "Doanh thu giảm do sản lượng xuất khẩu sụt giảm 12% [1].",
            [table_ev, prose_ev],
            "Tại sao doanh thu giảm?",
        )
        is not None
    )
    assert (
        validate_output(
            "Doanh thu giảm do sản lượng xuất khẩu sụt giảm [2].\nSản lượng còn tiếp tục giảm.",
            [table_ev, prose_ev],
            "Tại sao doanh thu giảm?",
        )
        is not None
    )

    # 4. computed_numbers permits Decimal results (dot and comma variants) while blocking ungrounded numbers.
    assert (
        validate_output(
            "Tăng trưởng doanh thu giảm -12,50% dựa trên số liệu [1].",
            [table_ev],
            computed_numbers={"12.50"},
        )
        is None
    )
    assert (
        validate_output(
            "Tăng trưởng doanh thu giảm 99,99% [1].",
            [table_ev],
            computed_numbers={"12.50"},
        )
        is not None
    )


def test_service_synthesize_labels_prose_vs_table_and_preserves_sentences(tmp_path, monkeypatch):
    from financial_rag.models import Chunk as ChunkModel

    captured: list[dict] = []

    def _mock_post(_s, path, body):
        if path == "/v1/qa/synthesize":
            captured.append(body)
            return {
                "answer": "Doanh thu giảm do sản lượng xuất khẩu sụt giảm 12% [1].",
                "model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "elapsed_seconds": 0.2,
            }
        raise AssertionError(f"Unexpected call: {path}")

    monkeypatch.setattr(colab_client, "_post_json", _mock_post)
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "qa2",
            colab_gpu_url="https://demo.trycloudflare.com",
        )
    )
    long_prose = (
        "Thuyết minh V.20 biến động kết quả kinh doanh trong kỳ báo cáo. " * 14
        + "Doanh thu giảm do sản lượng xuất khẩu sụt giảm 12% do thị trường suy yếu."
    )
    svc.retriever.upsert(
        [
            ChunkModel(
                id="note-prose",
                document_id="doc-qa2",
                source="qa2.pdf",
                page=19,
                text=long_prose,
                extraction_method="text",
            ),
            ChunkModel(
                id="tbl-num",
                document_id="doc-qa2",
                source="qa2.pdf",
                page=4,
                text="Doanh thu thuần  10  880.000.000  1.000.000.000",
                financial_rows=[{"metric": "Doanh thu thuần", "metric_code": "10", "value": 880_000_000}],
            ),
        ]
    )
    ans = svc.ask("Tại sao doanh thu giảm?", document_id="doc-qa2", use_llm=True)
    assert ans.mode == "llm"
    assert ans.answer_status == "answered"
    assert len(captured) == 1
    sent_evidence = captured[0]["evidence"]
    assert len(sent_evidence) <= 12000
    assert "[LOẠI: VĂN BẢN THUYẾT MINH]" in sent_evidence
    assert "[LOẠI: BẢNG SỐ LIỆU]" in sent_evidence


def test_colab_qa_llm_4bit_routing_and_vram_eviction(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from scripts import colab_gpu_server as server

    class _FakeTensor:
        def __init__(self, shape=(1, 4)):
            self.shape = shape

        def __getitem__(self, item):
            return _FakeTensor((max(1, self.shape[-1] - 4),))

        def to(self, _dev):
            return self

    class _FakeBatch(dict):
        def to(self, _dev):
            return self

    class _CtxNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    qa_load_kwargs: list[dict] = []
    vlm_called = 0
    qa_called = 0

    class _FakeTokenizer:
        def apply_chat_template(self, _msgs, tokenize=False, add_generation_prompt=True, **_kw):
            assert not tokenize and add_generation_prompt
            return "<qa-prompt>"

        def __call__(self, _texts, return_tensors="pt"):
            return _FakeBatch({"input_ids": _FakeTensor((1, 4))})

        def decode(self, _trimmed, skip_special_tokens=True):
            assert skip_special_tokens
            if qa_called == 2:
                return '{"statement": "income", "metric_code": "10", "periods": ["2025"], "operation": "lookup"}'
            return "Doanh thu thuần năm 2025 đạt 500 tỷ VND [1]."

    class _FakeCausalLM:
        device = "cuda:0"

        def eval(self):
            return self

        def generate(self, **_kwargs):
            nonlocal qa_called
            qa_called += 1
            return [_FakeTensor((1, 10))]

    class _FakeQwenVLM:
        device = "cuda:0"

        def eval(self):
            return self

        def generate(self, **_kwargs):
            nonlocal vlm_called
            vlm_called += 1
            return [_FakeTensor((1, 10))]

    class _FakeVLMProc:
        def apply_chat_template(self, _msgs, tokenize=False, add_generation_prompt=True):
            return "<vlm-prompt>"

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            return _FakeBatch({"input_ids": _FakeTensor((1, 4))})

        def decode(self, _trimmed, skip_special_tokens=True):
            return "Doanh thu thuần năm 2025 đạt 500 tỷ VND [1]."

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.inference_mode = lambda: _CtxNoGrad()
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_transformers = ModuleType("transformers")
    fake_transformers.BitsAndBytesConfig = lambda **kw: {"bnb": kw}
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeTokenizer())
    fake_transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda model_id, **kw: (qa_load_kwargs.append({"model_id": model_id, **kw}), _FakeCausalLM())[1]
    )
    fake_transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeVLMProc())
    fake_transformers.Qwen2_5_VLForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: _FakeQwenVLM()
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    monkeypatch.setenv("COLAB_QA_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setenv("COLAB_QA_4BIT", "true")
    monkeypatch.setenv("COLAB_OFFLOAD_IDLE_MODELS", "true")
    clean_state = {k: None for k in server._STATE}
    # Pre-seed loaded idle heavy VLM/PaddleOCR-VL plus lightweight FP16 reranker/embedder.
    clean_state["vlm"] = _FakeQwenVLM()
    clean_state["processor"] = _FakeVLMProc()
    clean_state["paddle_vl"] = object()
    clean_state["reranker"] = object()
    clean_state["embedder"] = object()
    monkeypatch.setattr(server, "_STATE", clean_state)

    def _dynamic_gpu():
        used = (
            1.2  # base CUDA/PyTorch workspace overhead on T4
            + (3.2 if server._STATE["vlm"] is not None else 0.0)
            + (3.0 if server._STATE["paddle_vl"] is not None else 0.0)
            + (5.2 if server._STATE["qa_llm"] is not None else 0.0)
            + (1.1 if server._STATE["reranker"] is not None else 0.0)
            + (1.15 if server._STATE["embedder"] is not None else 0.0)
        )
        return {"available": True, "name": "Tesla T4", "vram_free_gb": round(15.0 - used, 2), "vram_total_gb": 15.0}

    monkeypatch.setattr(server, "_gpu_info", _dynamic_gpu)

    # 1. Text QA routes to qa_llm (4-bit FP16) and evicts vlm/paddle_vl first while keeping FP16 reranker/embedder.
    synth = server.synthesize(
        server.SynthesizeRequest(
            question="Doanh thu thuần?",
            evidence="[1] Trang 4: [LOẠI: BẢNG SỐ LIỆU]\nDoanh thu thuần 500 tỷ VND",
        )
    )
    assert synth["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert qa_called == 1 and vlm_called == 0
    assert qa_load_kwargs[0]["torch_dtype"] == "float16"
    assert qa_load_kwargs[0]["quantization_config"]["bnb"]["load_in_4bit"] is True
    assert qa_load_kwargs[0]["quantization_config"]["bnb"]["bnb_4bit_compute_dtype"] == "float16"
    assert server._STATE["vlm"] is None
    assert server._STATE["paddle_vl"] is None
    assert server._STATE["reranker"] is not None
    assert server._STATE["embedder"] is not None

    intent = server.parse_intent(
        server.IntentRequest(
            question="Doanh thu thuần?",
            metrics=[{"statement": "income", "metric_code": "10", "phrase": "Doanh thu thuần"}],
        )
    )
    assert intent["metric_code"] == "10" and qa_called == 2

    h = server.health()
    assert h["models"]["qa_llm"] == "Qwen/Qwen2.5-7B-Instruct"
    assert h["models"]["qa_llm_loaded"] is True
    assert "reranker_loaded" in h["models"]

    # 2. Switching to image VLM (parse_chart / _run_vlm) offloads idle qa_llm when T4 VRAM is tight.
    monkeypatch.setitem(server._STATE, "vlm", None)
    monkeypatch.setitem(server._STATE, "processor", None)
    monkeypatch.setitem(server._STATE, "reranker", None)
    # Artificially trigger low free VRAM (< 4.0) while qa_llm is still loaded before loading VLM.
    monkeypatch.setitem(server._STATE, "paddle_vl", object())
    server._run_vlm([{"role": "user", "content": "chart"}], max_new_tokens=50)
    assert server._STATE["qa_llm"] is None
    assert vlm_called == 1

    # 3. Empty COLAB_QA_LLM_MODEL falls back cleanly to VLM.
    monkeypatch.setenv("COLAB_QA_LLM_MODEL", "")
    fb = server.synthesize(
        server.SynthesizeRequest(
            question="Doanh thu thuần?",
            evidence="[1] Trang 4: Doanh thu thuần 500 tỷ VND",
        )
    )
    assert fb["model"] == server.VLM_MODEL_ID
    assert vlm_called == 2

    # 4. Notebook JSON sanity check for QA-3 updates.
    from pathlib import Path

    nb_path = Path(__file__).resolve().parents[1] / "colab_gpu_worker.ipynb"
    nb_src = "\n".join(
        "".join(cell.get("source", []))
        for cell in json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "Qwen/Qwen2.5-7B-Instruct" in nb_src
    assert "BAAI/bge-reranker-v2-m3" in nb_src
    assert "COLAB_QA_4BIT" in nb_src


def test_dedupe_boxes_collapses_overlapping_duplicates_on_server_and_client(tmp_path):
    import pymupdf

    from financial_rag.ingestion import DocumentLoader
    from scripts import colab_gpu_server as server

    # Two nearly identical overlapping boxes (like page 6 charts) + one distinct box.
    dup_a = [344.71, 565.07, 553.83, 734.64]  # larger
    dup_b = [344.92, 565.18, 553.42, 701.98]  # smaller duplicate inside dup_a
    other = [40.0, 100.0, 220.0, 260.0]

    deduped = server._dedupe_boxes([dup_b, other, dup_a, [10.0, 10.0, 10.0, 50.0]])
    assert deduped == [dup_a, other]

    pdf_path = tmp_path / "dedupe.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=850)
        payload = {
            "lines": [],
            "tables": [dup_b, dup_a, other],
            "charts": [dup_b, dup_a, other],
            "structured_tables": [],
            "warnings": [],
        }
        _spans, tboxes, cboxes, _st, _warns = DocumentLoader._decode_colab_page_payload(
            page, payload, 1.0, (0, 0)
        )
        assert len(tboxes) == 2
        assert len(cboxes) == 2
        assert tboxes[0] == pytest.approx(dup_a, abs=1e-2)
        assert tboxes[1] == pytest.approx(other, abs=1e-2)
        assert cboxes[0] == pytest.approx(dup_a, abs=1e-2)
        assert cboxes[1] == pytest.approx(other, abs=1e-2)
        pdf.save(pdf_path)


def test_colab_paddle_vl_time_budget_and_truncated_stop_fallback(monkeypatch):
    import base64
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    from scripts import colab_gpu_server as server

    class _FakePILImage:
        def __init__(self, width=400, height=300):
            self.width = width
            self.height = height

        def convert(self, _mode):
            return self

        def crop(self, box):
            return _FakePILImage(max(1, box[2] - box[0]), max(1, box[3] - box[1]))

        def resize(self, size, *_args):
            return _FakePILImage(size[0], size[1])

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
        sample_img = _FakePILImage(100, 100)
    else:
        from PIL import Image

        img = Image.new("RGB", (400, 300), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        sample_img = Image.new("RGB", (100, 100), color="white")

    for slot in ("doclayout", "ocr", "vietocr", "slanet", "paddle_vl", "paddle_processor"):
        monkeypatch.setitem(server._STATE, slot, None)
    monkeypatch.setenv("COLAB_TABLE_ENGINE", "paddleocr_vl")
    monkeypatch.setenv("COLAB_PADDLE_VL_PAGE_BUDGET", "15")
    monkeypatch.setenv("COLAB_PADDLE_VL_TABLE_TIMEOUT", "10")

    class _FakeDetBoxes:
        xyxy = SimpleNamespace(
            cpu=lambda: SimpleNamespace(
                numpy=lambda: np.array(
                    [
                        [20.0, 20.0, 380.0, 140.0],
                        [20.0, 160.0, 380.0, 280.0],
                    ]
                )
            )
        )
        cls = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([5, 5])))

        def __len__(self):
            return 2

    class _FakeDocLayout:
        def predict(self, *_args, **_kwargs):
            return [SimpleNamespace(names={5: "table"}, boxes=_FakeDetBoxes())]

    class _FakeSLANet:
        def __call__(self, _bgr):
            return SimpleNamespace(
                cell_bboxes=[[[5, 5, 160, 40], [160, 5, 340, 40]]],
                logic_points=[[[0, 0, 0, 0], [0, 0, 1, 1]]],
            )

    monkeypatch.setattr(server, "_get_doclayout", lambda: _FakeDocLayout())
    monkeypatch.setattr(server, "_get_vietocr", lambda: (_ for _ in ()).throw(RuntimeError("skip")))
    monkeypatch.setattr(server, "_run_rapidocr_lines", lambda _img: [])
    monkeypatch.setitem(server._STATE, "slanet", _FakeSLANet())

    # 1. When page elapsed time exceeds budget, parse_page skips PaddleOCR-VL and uses SLANet_plus.
    fake_now = {"t": 100.0}

    def fake_monotonic():
        val = fake_now["t"]
        fake_now["t"] += 10.0  # jumps past 15s budget before first table
        return val

    paddle_calls = []
    monkeypatch.setattr(server.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(
        server,
        "_extract_paddle_vl_table_colab",
        lambda *_a, **_k: paddle_calls.append(1),
    )
    res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert paddle_calls == []
    assert len(res["structured_tables"]) == 2
    assert all(t["engine"] == "slanet_plus" for t in res["structured_tables"])
    assert any("Hết ngân sách thời gian trang" in w for w in res["warnings"])

    # 2. _run_paddle_vl_table raises TimeoutError if generation stopped near max_time without closing tag.
    class _FakeTensor:
        def __init__(self, shape=(1, 4)):
            self.shape = shape

        def is_floating_point(self):
            return False

        def to(self, *_args, **_kwargs):
            return self

        def __getitem__(self, item):
            return _FakeTensor((1,)) if isinstance(item, slice) else self

    class _FakeModel:
        device = "cpu"
        dtype = None

        def generate(self, **kwargs):
            assert kwargs.get("max_time") == 10.0
            assert kwargs.get("max_new_tokens") == 1536
            return [_FakeTensor((1, 8))]

    class _FakeProcessor:
        def apply_chat_template(self, _msgs, tokenize=False, add_generation_prompt=True):
            return "<prompt>"

        def __call__(self, **_kwargs):
            return {"input_ids": _FakeTensor((1, 4))}

        def decode(self, _ids, skip_special_tokens=False):
            return "<otsl><fcel>A<fcel>B"  # truncated without </otsl>

    class _CtxNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = ModuleType("torch")
    fake_torch.inference_mode = lambda: _CtxNoGrad()
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(server, "_ensure_vram_budget", lambda **_k: [])
    monkeypatch.setattr(server, "_get_paddle_vl", lambda: (_FakeModel(), _FakeProcessor()))

    clock = iter([0.0, 10.0])
    monkeypatch.setattr(server.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="vượt giới hạn 10s/bảng"):
        server._run_paddle_vl_table(sample_img, max_time=10.0)

    # 3. _run_paddle_vl_table retries cleanly without max_time if model.generate raises TypeError.
    seen_kwargs = []

    class _NoMaxTimeModel:
        device = "cpu"
        dtype = None

        def generate(self, **kwargs):
            seen_kwargs.append(dict(kwargs))
            if "max_time" in kwargs:
                raise TypeError("unexpected keyword argument 'max_time'")
            return [_FakeTensor((1, 8))]

    class _ClosedProcessor(_FakeProcessor):
        def decode(self, _ids, skip_special_tokens=False):
            return "<otsl><fcel>A</otsl>"

    monkeypatch.setattr(server, "_get_paddle_vl", lambda: (_NoMaxTimeModel(), _ClosedProcessor()))
    clock2 = iter([0.0, 1.0])
    monkeypatch.setattr(server.time, "monotonic", lambda: next(clock2))
    assert server._run_paddle_vl_table(sample_img, max_time=10.0) == "<otsl><fcel>A</otsl>"
    assert "max_time" in seen_kwargs[0]
    assert "max_time" not in seen_kwargs[1]


def test_colab_rapidocr_empty_output_resets_and_parse_page_falls_back(monkeypatch):
    import base64
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    from scripts import colab_gpu_server as server

    noisy_arr = np.zeros((100, 100, 3), dtype=np.uint8)
    noisy_arr[:, 50:, :] = 255  # high contrast so std >> 5.0

    # 1. _run_rapidocr_det_boxes resets _STATE["ocr"] and retries on CPU when non-blank page returns [].
    det_calls = []

    def _get_ocr_det(*, force_cpu=False):
        det_calls.append(force_cpu)
        if not force_cpu:
            return lambda _bgr, **_kw: SimpleNamespace(boxes=[])
        return lambda _bgr, **_kw: SimpleNamespace(boxes=[[[10, 10], [80, 10], [80, 30], [10, 30]]])

    monkeypatch.setitem(server._STATE, "ocr", object())
    monkeypatch.setattr(server, "_get_rapidocr", _get_ocr_det)
    boxes = server._run_rapidocr_det_boxes(noisy_arr)
    assert boxes == [[10.0, 10.0, 80.0, 30.0]]
    assert det_calls == [False, True]

    # 2. _run_rapidocr_lines resets _STATE["ocr"] and retries on CPU when non-blank page returns [].
    line_calls = []

    def _get_ocr_lines(*, force_cpu=False):
        line_calls.append(force_cpu)
        if not force_cpu:
            return lambda _bgr: SimpleNamespace(boxes=[], txts=[], scores=[])
        return lambda _bgr: SimpleNamespace(
            boxes=[[[10, 10], [80, 10], [80, 30], [10, 30]]],
            txts=["Tổng tài sản"],
            scores=[0.99],
        )

    monkeypatch.setitem(server._STATE, "ocr", object())
    monkeypatch.setattr(server, "_get_rapidocr", _get_ocr_lines)
    lines = server._run_rapidocr_lines(noisy_arr)
    assert len(lines) == 1 and lines[0]["text"] == "Tổng tài sản"
    assert line_calls == [False, True]

    # 3. parse_page falls back to _run_rapidocr_lines when _run_rapidocr_det_boxes returns [].
    class _FakePILImage:
        width = 100
        height = 100

        def convert(self, _mode):
            return self

        def crop(self, _box):
            return self

        def __array__(self, dtype=None):
            return noisy_arr.astype(dtype) if dtype else noisy_arr

    if "PIL" not in sys.modules:
        fake_pil = ModuleType("PIL")
        fake_image_mod = ModuleType("PIL.Image")
        fake_image_mod.open = lambda _bio: _FakePILImage()
        fake_pil.Image = fake_image_mod
        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)
        b64 = base64.b64encode(b"fake-jpg").decode("ascii")
    else:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(noisy_arr).save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    monkeypatch.setattr(server, "_get_doclayout", lambda: (_ for _ in ()).throw(RuntimeError("skip")))
    monkeypatch.setattr(server, "_get_vietocr", lambda: SimpleNamespace(predict_batch=lambda c: ["Tổng tài sản" for _ in c]))
    monkeypatch.setattr(server, "_run_rapidocr_det_boxes", lambda _img: [])
    monkeypatch.setattr(
        server,
        "_run_rapidocr_lines",
        lambda _img: [{"text": "fallback", "bbox": [10, 10, 80, 30], "confidence": 0.9}],
    )
    res = server.parse_page(server.ImageRequest(image_base64=b64))
    assert len(res["lines"]) == 1
    assert res["lines"][0]["text"] == "Tổng tài sản"
    assert res["ocr_engine"] == "vietocr+rapidocr"


def test_validate_output_accepts_equivalent_dates_and_thousands_and_within_1pct_unit_conversion():
    evidence = [
        Evidence(
            chunk_id="c1",
            source="dgw.pdf",
            page=8,
            text="Đầu tư tài chính dài hạn (mã 260): 2026-06-30: 36.259.250.864 VND",
            score=1.0,
        )
    ]
    assert validate_output("Tại ngày 30.06.2026 là 36.259.250.864 VND [1].", evidence) is None
    assert validate_output("Tại ngày 30/6/2026 là 36,259,250,864 VND [1].", evidence) is None
    assert validate_output("Tại ngày 30/06/2026 là 36.259.250.864 VND [1].", evidence) is None
    assert validate_output("Khoản này khoảng 36,26 tỷ VND [1].", evidence) is None
    assert validate_output("Khoản này khoảng 37,5 tỷ VND [1].", evidence) is not None
    assert validate_output("Giá trị là 999 VND [1].", evidence) is not None


def test_service_ask_retries_on_number_mismatch_and_reports_rerank_error(tmp_path, monkeypatch):
    synth_calls = []

    def fake_post_json(_settings, path, payload, timeout=None):
        if path == "/v1/rerank":
            raise ColabGPUError("HTTP 500: CUDA out of memory")
        if path == "/v1/qa/parse_intent":
            return {"statement": None, "metric_code": None}
        if path == "/v1/qa/synthesize":
            synth_calls.append(payload["question"])
            if len(synth_calls) == 1:
                return {
                    "answer": "Tình hình đầu tư đạt khoảng 45,80 tỷ VND [1].",
                    "model": "Qwen2.5-7B-Instruct",
                    "elapsed_seconds": 0.2,
                }
            return {
                "answer": "Đầu tư tài chính dài hạn đạt 36.259.250.864 VND tại 2026-06-30 [1].",
                "model": "Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.3,
            }
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(colab_client, "_post_json", fake_post_json)
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            colab_gpu_url="https://demo.trycloudflare.com",
            colab_rerank_enabled=True,
        )
    )
    path = tmp_path / "report.txt"
    path.write_text(
        "Đầu tư tài chính dài hạn tại ngày 2026-06-30 đạt 36.259.250.864 VND.",
        encoding="utf-8",
    )
    doc = svc.ingest(path, ticker="DGW", year=2026)
    res = svc.ask(
        "Tình hình đầu tư tài chính dài hạn ra sao?",
        document_id=doc["document_id"],
        use_llm=True,
    )
    assert len(synth_calls) == 2
    assert "NGUYÊN VĂN" in synth_calls[1]
    assert res.mode == "llm"
    assert res.answer_status == "answered"
    assert "36.259.250.864" in res.answer
    assert any("CUDA out of memory" in w for w in res.warnings)


def test_colab_reranker_recovers_from_cuda_oom(monkeypatch):
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_gpu_server as server

    calls = []
    evicted = []

    class _FlakyReranker:
        def predict(self, pairs, batch_size=16):
            calls.append((batch_size, len(pairs[0][1])))
            if batch_size == 16:
                raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
            return [0.2, 0.9]

    monkeypatch.setattr(server, "_get_reranker", lambda: _FlakyReranker())
    monkeypatch.setattr(server, "_release_cuda_cache", lambda: None)
    monkeypatch.setattr(
        server,
        "_ensure_vram_budget",
        lambda min_free_gb=3.5, keep=None: evicted.append((min_free_gb, keep)) or ["qa_llm"],
    )
    res = server.rerank(
        server.RerankRequest(query="q", passages=["a" * 3000, "b" * 100], top_n=2)
    )
    assert calls == [(16, 1500), (4, 1500)]
    assert evicted and evicted[0][1] == {"reranker"}
    assert res["ranked_indices"] == [1, 0]






