"""Unit tests for Part A (Local ONNX/CPU Reranker & Colab T4 Concurrency/Retry)
and Part B (Program-of-Thought JSON Extraction + Safe AST Financial Calculator).
"""

from __future__ import annotations

import io
import json
import sys
from decimal import Decimal
from types import ModuleType, SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest
from fastapi.testclient import TestClient

from financial_rag import colab_client
from financial_rag.config import Settings
from financial_rag.models import Chunk, Evidence
from financial_rag.pot import (
    ExtractedPotFact,
    PotEvaluationError,
    PotVerificationError,
    evaluate_pot_formula,
    execute_pot_program,
    try_parse_pot_json,
)
from financial_rag.reranker import OnnxCpuReranker, rerank_dispatch
from financial_rag.service import FinancialRAGService


def test_local_onnx_cpu_reranker_offloads_colab_gpu(tmp_path, monkeypatch):
    onnx_dir = tmp_path / "bge_onnx"
    onnx_dir.mkdir()
    onnx_file = onnx_dir / "model.onnx"
    onnx_file.write_bytes(b"fake-onnx-weights")

    captured_providers: list[list[str]] = []

    class _FakeInput:
        def __init__(self, name: str):
            self.name = name

    class _FakeOrtSession:
        def __init__(self, path: str, sess_options=None, providers=None):
            assert path == str(onnx_file.resolve())
            captured_providers.append(list(providers or []))

        def get_inputs(self):
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _out_names, feeds):
            # Score passage higher when attention_mask sum (length) matches financial target row
            batch_n = feeds["input_ids"].shape[0]
            scores = np.asarray([[0.12], [0.94]][:batch_n], dtype=np.float32)
            return [scores]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = lambda: SimpleNamespace(graph_optimization_level=None)
    fake_ort.GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL=99)
    fake_ort.InferenceSession = _FakeOrtSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_path):
            def _tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="np"):
                n = len(pairs)
                return {
                    "input_ids": np.ones((n, 8), dtype=np.int64),
                    "attention_mask": np.ones((n, 8), dtype=np.int64),
                }

            return _tok

    fake_tr = ModuleType("transformers")
    fake_tr.AutoTokenizer = _FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)

    # Ensure Colab network is NEVER touched when rerank_backend="onnx"
    monkeypatch.setattr(
        "financial_rag.colab_client.urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Colab GPU must not be called for local ONNX rerank")),
    )

    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        rerank_backend="onnx",
        rerank_model_path=str(onnx_dir),
        colab_gpu_url="https://demo.trycloudflare.com",
    )
    reranker = OnnxCpuReranker(str(onnx_dir))
    scores = reranker.score_pairs("Đầu tư tài chính dài hạn", ["Mục lục trang 1", "Đầu tư tài chính dài hạn: 36,26 tỷ"])
    assert captured_providers == [["CPUExecutionProvider"]]
    assert scores[1] > scores[0]

    ranked = rerank_dispatch(
        cfg,
        "Đầu tư tài chính dài hạn",
        ["Mục lục trang 1", "Đầu tư tài chính dài hạn: 36,26 tỷ"],
        top_n=2,
    )
    assert ranked[0][0] == 1


def test_local_cpu_reranker_works_zero_dependency_without_colab(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "financial_rag.colab_client.urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("No Colab call in cpu rerank mode")),
    )
    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "cpu_rerank",
            rerank_backend="cpu",
            rerank_candidates=10,
        )
    )
    svc.retriever.upsert(
        [
            Chunk(
                id="c-noise",
                document_id="d-cpu",
                source="r.pdf",
                page=1,
                text="Mục lục tham khảo thuyết minh báo cáo trang 25",
            ),
            Chunk(
                id="c-target",
                document_id="d-cpu",
                source="r.pdf",
                page=25,
                text="Thuyết minh 14: Đầu tư tài chính dài hạn năm 2026 gồm trái phiếu nắm giữ đến ngày đáo hạn 36.259.250.864 VND",
            ),
        ]
    )
    res = svc.ask("Chi tiết thuyết minh đầu tư tài chính dài hạn năm 2026 gồm những gì?", document_id="d-cpu")
    assert res.evidence and res.evidence[0].chunk_id == "c-target"


def test_colab_client_backoff_retry_and_server_cpu_rerank_async_queue(monkeypatch):
    from scripts import colab_gpu_server as server

    # 1. Client retries transient HTTP 503 busy error with backoff and succeeds on 2nd attempt
    attempts = 0

    class _FakeResp:
        def __init__(self, data: dict):
            self._buf = io.BytesIO(json.dumps(data).encode("utf-8"))

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def flaky_urlopen(req, timeout=45):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                {"Retry-After": "0.01"},
                io.BytesIO(b'{"detail": "queue busy"}'),
            )
        return _FakeResp({"scores": [0.2, 0.91], "ranked_indices": [1, 0], "model": "bge"})

    monkeypatch.setattr(colab_client, "urlopen", flaky_urlopen)
    cfg = Settings(
        _env_file=None,
        colab_gpu_url="https://demo.trycloudflare.com",
        colab_max_retries=2,
        colab_retry_backoff=0.01,
    )
    pairs = colab_client.rerank_passages(cfg, "doanh thu", ["a", "b"], top_n=2)
    assert attempts == 2
    assert pairs == [(1, 0.91), (0, 0.2)]

    # 2. Colab T4 server defaults reranker to CPU so loaded qa_llm stays in GPU VRAM + async queue middleware works
    monkeypatch.setenv("COLAB_RERANK_DEVICE", "cpu")
    monkeypatch.setattr(server, "API_TOKEN", "")
    clean_state = {**server._STATE, "qa_llm": object(), "reranker": None, "reranker_device": None}
    monkeypatch.setattr(server, "_STATE", clean_state)
    monkeypatch.setattr(
        server,
        "_gpu_info",
        lambda: {"available": True, "name": "Tesla T4", "vram_free_gb": 1.8, "vram_total_gb": 15.0},
    )

    fake_st = ModuleType("sentence_transformers")

    class _FakeCE:
        def __init__(self, model_id, device="cpu", **_kw):
            self.device = device

        def predict(self, pairs, batch_size=16):
            assert self.device == "cpu"
            return [0.88 for _ in pairs]

    fake_st.CrossEncoder = _FakeCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    with TestClient(server.app) as client:
        resp = client.post("/v1/rerank", json={"query": "LNST", "passages": ["LNST đạt 100 tỷ"]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["device"] == "cpu"
        # Loaded QA LLM was NOT evicted from Tesla T4 VRAM!
        assert server._STATE["qa_llm"] is not None


def test_pot_scenario_1_direct_lookup(tmp_path, monkeypatch):
    """Scenario 1 (Part B.5): Direct lookup via PoT JSON (`intent='lookup'`, `formula=null`)."""
    pot_payload = {
        "intent": "lookup",
        "extracted_facts": [
            {
                "name": "ky_quy_dai_han_2026",
                "value": 36259250864,
                "unit": "VND",
                "period": "30/06/2026",
                "source_id": 1,
            }
        ],
        "formula": None,
        "reasoning": "Khoản ký quỹ và đầu tư nắm giữ đến ngày đáo hạn tại ngày 30/06/2026",
    }

    monkeypatch.setattr(
        colab_client,
        "_post_json",
        lambda _s, path, _body, **_kw: (
            {
                "answer": json.dumps(pot_payload, ensure_ascii=False),
                "pot": pot_payload,
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "elapsed_seconds": 0.35,
            }
            if path == "/v1/qa/synthesize"
            else {"statement": None, "metric_code": None}
        ),
    )

    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "pot_lookup",
            colab_gpu_url="https://demo.trycloudflare.com",
        )
    )
    svc.retriever.upsert(
        [
            Chunk(
                id="c-note-14",
                document_id="doc-pot-1",
                source="bctc.pdf",
                page=24,
                text="Thuyết minh 14: Khoản ký quỹ và đầu tư nắm giữ đến ngày đáo hạn tại 30/06/2026 là 36.259.250.864 VND.",
            )
        ]
    )
    res = svc.ask(
        "Trong thuyết minh 14, khoản ký quỹ và đầu tư nắm giữ đến ngày đáo hạn là bao nhiêu?",
        document_id="doc-pot-1",
        use_llm=True,
    )
    assert res.answer_status == "answered"
    assert res.mode == "llm"
    assert res.reason_code == "colab_pot_lookup"
    assert "36.259.250.864 VND" in res.answer
    assert "[1]" in res.answer


def test_pot_scenario_2_growth_calculation_with_negative_numbers(tmp_path, monkeypatch):
    """Scenario 2 (Part B.5): Growth calculation with negative base using `(A - B) / abs(B) * 100`."""
    # Period 2025 loss = (20.000.000.000) VND (-20B); Period 2026 profit = 10.000.000.000 VND (+10B)
    # Python AST must compute: (10B - (-20B)) / abs(-20B) * 100 = +150,00%
    def _mock_pot_synth(_s, path, body, **_kw):
        if path != "/v1/qa/synthesize":
            return {"statement": None, "metric_code": None}
        ev_txt = body["evidence"]
        # Determine which citation index [1] vs [2] holds 2026 vs 2025 in retrieved evidence
        first_block = ev_txt.split("[2]")[0]
        sid_2026 = 1 if "năm 2026" in first_block else 2
        sid_2025 = 2 if sid_2026 == 1 else 1
        pot_payload = {
            "intent": "calculation",
            "extracted_facts": [
                {
                    "name": "lnst_2026",
                    "value": 10000000000,
                    "unit": "VND",
                    "period": "2026",
                    "source_id": sid_2026,
                },
                {
                    "name": "lnst_2025",
                    "value": -20000000000,
                    "unit": "VND",
                    "period": "2025",
                    "source_id": sid_2025,
                },
            ],
            "formula": "(lnst_2026 - lnst_2025) / abs(lnst_2025) * 100",
            "reasoning": "Tỷ lệ tăng trưởng lợi nhuận sau thuế năm 2026 so với nền lỗ năm 2025",
        }
        return {
            "answer": json.dumps(pot_payload, ensure_ascii=False),
            "pot": pot_payload,
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "elapsed_seconds": 0.48,
        }

    monkeypatch.setattr(colab_client, "_post_json", _mock_pot_synth)

    svc = FinancialRAGService(
        Settings(
            _env_file=None,
            data_dir=tmp_path / "pot_neg_growth",
            colab_gpu_url="https://demo.trycloudflare.com",
        )
    )
    svc.retriever.upsert(
        [
            Chunk(
                id="c-2025",
                document_id="doc-pot-2",
                source="bctc.pdf",
                page=6,
                text="Kết quả kinh doanh năm 2025: Lợi nhuận sau thuế ghi nhận mức lỗ (20.000.000.000) VND.",
            ),
            Chunk(
                id="c-2026",
                document_id="doc-pot-2",
                source="bctc.pdf",
                page=7,
                text="Kết quả kinh doanh năm 2026: Lợi nhuận sau thuế phục hồi đạt 10.000.000.000 VND.",
            ),
        ]
    )

    res = svc.ask(
        "Tính tỷ lệ tăng trưởng lợi nhuận sau thuế năm 2026 so với năm 2025?",
        document_id="doc-pot-2",
        use_llm=True,
    )
    assert res.answer_status == "answered"
    assert res.mode == "calculation"
    assert res.reason_code == "colab_pot_calculation"
    assert "150,00%" in res.answer
    assert "[1]" in res.answer and "[2]" in res.answer
    assert "-20.000.000.000 VND" in res.answer
    assert "10.000.000.000 VND" in res.answer

    # Also verify negative-to-less-negative growth: -40 tỷ -> -10 tỷ => (-10 - (-40)) / abs(-40) * 100 = +75.00%
    facts_neg_to_neg = [
        ExtractedPotFact(name="ln_2026", value=Decimal(-10), unit="tỷ đồng", period="2026", source_id=1),
        ExtractedPotFact(name="ln_2025", value=Decimal(-40), unit="tỷ đồng", period="2025", source_id=1),
    ]
    calc_out = evaluate_pot_formula("(ln_2026 - ln_2025) / abs(ln_2025) * 100", facts_neg_to_neg)
    assert calc_out.value == Decimal(75)
    assert calc_out.unit == "%"


def test_pot_safe_ast_blocks_unsafe_expressions_and_unverified_facts():
    facts = [
        ExtractedPotFact(name="no_phai_tra", value=Decimal(400), unit="tỷ đồng", period="2026", source_id=1),
        ExtractedPotFact(name="vcsh", value=Decimal(200), unit="tỷ đồng", period="2026", source_id=2),
    ]
    # Valid ratio without * 100 infers 'lần' for Nợ/VCSH; multi-step (no_nh + no_dh) / vcsh
    facts_3 = [
        ExtractedPotFact(name="no_ngan_han", value=Decimal(250), unit="tỷ đồng", period="2026", source_id=1),
        ExtractedPotFact(name="no_dai_han", value=Decimal(150), unit="tỷ đồng", period="2026", source_id=1),
        ExtractedPotFact(name="vcsh", value=Decimal(200), unit="tỷ đồng", period="2026", source_id=2),
    ]
    de_ratio = evaluate_pot_formula(
        "(no_ngan_han + no_dai_han) / vcsh",
        facts_3,
        question="Hệ số Nợ/VCSH là bao nhiêu?",
    )
    assert de_ratio.value == Decimal(2)
    assert de_ratio.unit == "lần"

    # Left-multiplied 100 * (a - b) / abs(b) also infers '%' cleanly
    left_pct = evaluate_pot_formula(
        "100 * (no_ngan_han - no_dai_han) / abs(no_dai_han)",
        facts_3,
    )
    assert left_pct.unit == "%"
    assert round(float(left_pct.value), 2) == 66.67

    # Unsafe AST constructs strictly forbidden (never eval())
    for unsafe_expr in (
        "__import__('os').system('whoami')",
        "eval('1+1')",
        "no_phai_tra ** 2",
        "no_phai_tra // vcsh",
        "sum([no_phai_tra, vcsh])",
        "no_phai_tra.real",
        "abs(no_phai_tra, vcsh)",
    ):
        with pytest.raises(PotEvaluationError):
            evaluate_pot_formula(unsafe_expr, facts)

    # Hallucinated extracted_fact value rejected against evidence
    ev = [Evidence(chunk_id="e1", source="a.pdf", page=1, text="Nợ phải trả: 400 tỷ đồng", score=1.0)]
    bad_prog = try_parse_pot_json(
        {
            "intent": "lookup",
            "extracted_facts": [
                {"name": "no_phai_tra", "value": 999, "unit": "tỷ đồng", "period": "2026", "source_id": 1}
            ],
            "formula": None,
            "reasoning": "Nợ phải trả",
        }
    )
    assert bad_prog is not None
    with pytest.raises(PotVerificationError):
        execute_pot_program(bad_prog, evidence=ev)
