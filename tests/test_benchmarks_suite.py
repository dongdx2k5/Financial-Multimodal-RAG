"""Tests for Phase 5 retrieval ablation and multi-report evaluation suite scripts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from financial_rag.models import AskResponse, Evidence

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ablation_mod = _load_script("benchmark_retrieval_ablation", "benchmark_retrieval_ablation.py")
eval_mod = _load_script("evaluate_suite", "evaluate_suite.py")


def test_ablation_scoring_and_aggregation():
    q1 = ablation_mod.score_retrieval_query(["c2", "c1", "c3"], {"c1", "c3"})
    assert q1["recall@1"] == pytest.approx(0.0)
    assert q1["recall@3"] == pytest.approx(1.0)
    assert q1["recall@5"] == pytest.approx(1.0)
    assert q1["mrr"] == pytest.approx(0.5)

    q2 = ablation_mod.score_retrieval_query(["c1", "c4"], {"c1"})
    assert q2["recall@1"] == pytest.approx(1.0)
    assert q2["mrr"] == pytest.approx(1.0)

    agg = ablation_mod.aggregate_ablation_metrics(
        [
            {"group": "explained_by", **q1},
            {"group": "sub_item_of", **q2},
        ]
    )
    assert agg["overall"]["count"] == 2
    assert agg["overall"]["recall@1"] == pytest.approx(0.5)
    assert agg["overall"]["mrr"] == pytest.approx(0.75)
    assert agg["by_group"]["explained_by"]["count"] == 1
    assert agg["by_group"]["sub_item_of"]["recall@1"] == pytest.approx(1.0)


def test_ablation_synthetic_cli_outputs_reports_and_shows_graph_gain(tmp_path: Path):
    out_dir = tmp_path / "ablation-out"
    rc = ablation_mod.main(["--synthetic", "--output", str(out_dir)])
    assert rc == 0

    report_json = out_dir / "report.json"
    report_md = out_dir / "report.md"
    assert report_json.is_file()
    assert report_md.is_file()

    payload = json.loads(report_json.read_text(encoding="utf-8"))
    configs = payload["configs"]
    assert set(configs) == {"lexical_only", "hybrid_dense", "hybrid_graph"}
    assert configs["hybrid_dense"]["dense_active"] is True
    assert configs["hybrid_graph"]["graph_active"] is True

    # Knowledge graph (EXPLAINED_BY + SUB_ITEM_OF) must improve or preserve overall & group recall/MRR
    lex = configs["lexical_only"]
    grp = configs["hybrid_graph"]
    assert grp["overall"]["mrr"] >= lex["overall"]["mrr"]
    assert grp["by_group"]["explained_by"]["recall@1"] >= lex["by_group"]["explained_by"]["recall@1"]
    assert grp["by_group"]["sub_item_of"]["recall@3"] >= lex["by_group"]["sub_item_of"]["recall@3"]

    md_text = report_md.read_text(encoding="utf-8")
    assert "EXPLAINED_BY" in md_text
    assert "SUB_ITEM_OF" in md_text


def test_ablation_refuses_writing_into_data_dir():
    with pytest.raises(ValueError, match="data/"):
        ablation_mod.main(["--synthetic", "--output", str(ROOT / "data" / "forbidden")])


def test_eval_suite_scoring_separates_valid_and_abstention():
    valid_ok = eval_mod.evaluate_case(
        AskResponse(
            answer="Tổng tài sản: 100 VND [1].",
            evidence=[
                Evidence(chunk_id="c1", source="a.pdf", page=8, text="100", score=1.0, bbox=[1, 2, 3, 4])
            ],
            mode="structured",
            answer_status="answered",
            reason_code="supported_fact",
        ),
        {
            "id": "v1",
            "group": "tt99_digital",
            "kind": "valid",
            "question": "Tổng tài sản?",
            "expected_value": "100",
            "expected_mode": "structured",
            "expected_page": 8,
            "require_bbox": True,
        },
    )
    assert valid_ok["passed"] is True

    valid_missing_bbox = eval_mod.evaluate_case(
        AskResponse(
            answer="Tổng tài sản: 100 VND [1].",
            evidence=[Evidence(chunk_id="c1", source="a.pdf", page=8, text="100", score=1.0, bbox=None)],
            mode="structured",
            answer_status="answered",
        ),
        {
            "id": "v2",
            "group": "tt99_digital",
            "kind": "valid",
            "question": "Tổng tài sản?",
            "expected_value": "100",
            "expected_mode": "structured",
            "expected_page": 8,
            "require_bbox": True,
        },
    )
    assert valid_missing_bbox["passed"] is False

    trap_ok = eval_mod.evaluate_case(
        AskResponse(
            answer="Hãy chọn báo cáo.",
            evidence=[],
            mode="evidence",
            answer_status="needs_clarification",
            reason_code="document_required",
        ),
        {
            "id": "t1",
            "group": "adversarial_abstention",
            "kind": "abstention",
            "question": "Doanh thu?",
            "expected_status": "needs_clarification",
            "expected_reason_code": "document_required",
            "expected_mode": "evidence",
        },
    )
    assert trap_ok["passed"] is True

    summary = eval_mod.summarize_eval_results([valid_ok, valid_missing_bbox, trap_ok])
    assert summary["valid_qa"] == {"passed": 1, "total": 2, "accuracy": 0.5}
    assert summary["abstention"] == {"passed": 1, "total": 1, "accuracy": 1.0}


def test_eval_suite_synthetic_cli_passes_all_groups(tmp_path: Path):
    out_dir = tmp_path / "eval-out"
    rc = eval_mod.main(["--synthetic", "--output", str(out_dir)])
    assert rc == 0

    report_json = out_dir / "report.json"
    report_md = out_dir / "report.md"
    assert report_json.is_file()
    assert report_md.is_file()

    payload = json.loads(report_json.read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["valid_qa"]["accuracy"] == 1.0
    assert summary["abstention"]["accuracy"] == 1.0
    assert set(summary["by_group"]) >= {
        "tt99_digital",
        "tt200_digital",
        "scan_structured_table",
        "paginated_table",
        "adversarial_abstention",
    }
    md_text = report_md.read_text(encoding="utf-8")
    assert "Valid QA Accuracy" in md_text
    assert "Abstention Accuracy" in md_text


def test_eval_suite_refuses_writing_into_data_dir():
    with pytest.raises(ValueError, match="data/"):
        eval_mod.main(["--synthetic", "--output", str(ROOT / "data" / "forbidden")])
