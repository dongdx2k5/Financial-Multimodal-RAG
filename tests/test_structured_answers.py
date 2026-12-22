from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from financial_rag.answers import factual_answer
from financial_rag.graph import KnowledgeGraph
from financial_rag.models import Chunk, FinancialFact


def _wrap_graph(graph: nx.MultiDiGraph) -> KnowledgeGraph:
    kg = KnowledgeGraph.__new__(KnowledgeGraph)
    kg.path = Path("unused.json")
    kg.graph = graph
    return kg


def fake_service():
    graph = nx.MultiDiGraph()
    chunks = []
    for date, value in [("2026-01-01", 100), ("2026-03-31", 120)]:
        chunk = Chunk(
            id=date,
            document_id="report",
            source="report.pdf",
            page=8,
            text=f"Tổng tài sản: {date}: {value} VND",
            financial_rows=[{"value": value}],
        )
        fact = FinancialFact(
            id="fact" + date,
            metric="Tổng tài sản",
            value=value,
            raw_value=str(value),
            unit="VND",
            period=2026,
            chunk_id=date,
            source="report.pdf",
            page=8,
            confidence=0.7,
            document_id="report",
            period_label=date,
            period_kind="instant",
            scope="separate",
            metric_code="280",
            statement="balance",
        )
        graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
        chunks.append(chunk)
    return SimpleNamespace(
        graph=_wrap_graph(graph), retriever=SimpleNamespace(chunks=chunks)
    )


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Tổng tài sản đầu năm 2026", "100 VND"),
        ("Tổng tài sản cuối kỳ 2026", "120 VND"),
        ("Tổng tài sản ngày 1/1/2026", "100 VND"),
    ],
)
def test_exact_dates(question, expected):
    result = factual_answer(fake_service(), question, "report")
    assert result.mode == "structured"
    assert expected in result.answer
    assert result.evidence[0].page == 8


@pytest.mark.parametrize(
    "question",
    [
        "Tổng tài sản 2024",
        "Tổng tài sản hợp nhất 2026",
        "Tổng tài sản ngày 30/6/2026",
    ],
)
def test_wrong_period_or_scope(question):
    result = factual_answer(fake_service(), question, "report")
    assert result.mode == "evidence"
    assert not result.evidence


def test_review_blocks_numeric_answer():
    service = fake_service()
    service.graph.graph.nodes["fact2026-03-31"]["quality"] = "needs_review"
    assert factual_answer(service, "Tổng tài sản", "report").mode == "evidence"


def test_multi_metric_does_not_silently_drop_question():
    assert factual_answer(fake_service(), "Tổng tài sản và nợ phải trả", "report") is None


def test_opening_balance_accepts_prior_dec_31():
    graph = nx.MultiDiGraph()
    chunks = []
    for date, value in [("2025-12-31", 95), ("2026-03-31", 120)]:
        chunk = Chunk(
            id=date,
            document_id="report",
            source="report.pdf",
            page=8,
            text=f"Tổng tài sản: {date}: {value} VND",
            financial_rows=[{"value": value}],
        )
        fact = FinancialFact(
            id="fact" + date,
            metric="Tổng tài sản",
            value=value,
            raw_value=str(value),
            unit="VND",
            period=int(date[:4]),
            chunk_id=date,
            source="report.pdf",
            page=8,
            confidence=0.7,
            document_id="report",
            period_label=date,
            period_kind="instant",
            scope="separate",
            metric_code="280",
            statement="balance",
        )
        graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
        chunks.append(chunk)
    svc = SimpleNamespace(graph=_wrap_graph(graph), retriever=SimpleNamespace(chunks=chunks))
    res = factual_answer(svc, "Tổng tài sản đầu năm 2026", "report")
    assert res is not None and res.mode == "structured" and "95 VND" in res.answer


def test_balance_sheet_ratio_query():
    graph = nx.MultiDiGraph()
    chunks = []
    for code, metric, value in [("300", "Nợ phải trả", 100), ("400", "Vốn chủ sở hữu", 200)]:
        chunk = Chunk(
            id=code,
            document_id="report",
            source="report.pdf",
            page=9,
            text=f"{metric}: 2026-03-31: {value} VND",
            financial_rows=[{"value": value}],
        )
        fact = FinancialFact(
            id="fact-" + code,
            metric=metric,
            value=value,
            raw_value=str(value),
            unit="VND",
            period=2026,
            chunk_id=code,
            source="report.pdf",
            page=9,
            confidence=0.7,
            document_id="report",
            period_label="2026-03-31",
            period_kind="instant",
            scope="separate",
            metric_code=code,
            statement="balance",
        )
        graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
        chunks.append(chunk)
    svc = SimpleNamespace(graph=_wrap_graph(graph), retriever=SimpleNamespace(chunks=chunks))
    res = factual_answer(svc, "Hệ số nợ trên vốn chủ sở hữu", "report")
    assert res is not None and res.mode == "calculation" and "50,00 %" in res.answer


def test_policy_question_routes_to_narrative():
    assert (
        factual_answer(fake_service(), "Tóm tắt chính sách ghi nhận tổng tài sản", "report") is None
    )


def test_multi_metric_lookup_and_time_phrase():
    graph = nx.MultiDiGraph()
    chunks = []
    for code, metric, value in [("280", "Tổng tài sản", 2700), ("400", "Vốn chủ sở hữu", 1850)]:
        chunk = Chunk(
            id=f"c-{code}",
            document_id="report",
            source="report.pdf",
            page=10 if code == "280" else 11,
            text=f"{metric}: 2026-06-30: {value} VND",
            financial_rows=[{"value": value}],
        )
        fact = FinancialFact(
            id=f"f-{code}",
            metric=metric,
            value=value,
            raw_value=str(value),
            unit="VND",
            period=2026,
            chunk_id=chunk.id,
            source="report.pdf",
            page=chunk.page,
            confidence=0.8,
            document_id="report",
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            metric_code=code,
            statement="balance",
        )
        graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
        chunks.append(chunk)
    svc = SimpleNamespace(graph=_wrap_graph(graph), retriever=SimpleNamespace(chunks=chunks))

    single = factual_answer(svc, "Tổng tài sản tại thời điểm cuối kỳ 2026 là bao nhiêu?", "report")
    assert single is not None and single.mode == "structured" and "2.700 VND" in single.answer

    multi = factual_answer(
        svc,
        "Tổng tài sản và Vốn chủ sở hữu tại thời điểm cuối kỳ 2026 là bao nhiêu?",
        "report",
    )
    assert multi is not None and multi.mode == "structured"
    assert "2.700 VND" in multi.answer and "[1]" in multi.answer
    assert "1.850 VND" in multi.answer and "[2]" in multi.answer
    assert len(multi.evidence) == 2


def _build_standard_service(standard: str, ticker: str, items: list[tuple[str, str, str, int, str]]):
    graph = nx.MultiDiGraph()
    graph.add_node(
        "report",
        kind="Report",
        ticker=ticker,
        accounting_standard=standard,
        scope="consolidated",
    )
    chunks = []
    for statement, code, metric, value, raw_value in items:
        chunk = Chunk(
            id=f"c-{statement}-{code}",
            document_id="report",
            source="report.pdf",
            page=8,
            text=f"{metric} (mã {code}): 2026-06-30: {raw_value} VND",
            financial_rows=[{"value": value}],
        )
        fact = FinancialFact(
            id=f"f-{statement}-{code}",
            metric=metric,
            value=value,
            raw_value=raw_value,
            unit="VND",
            period=2026,
            chunk_id=chunk.id,
            source="report.pdf",
            page=8,
            confidence=0.9,
            document_id="report",
            period_label="2026-06-30",
            period_kind="instant",
            scope="consolidated",
            metric_code=code,
            statement=statement,
        )
        graph.add_node(fact.id, kind="Fact", **fact.model_dump(exclude={"id"}))
        chunks.append(chunk)
    return SimpleNamespace(graph=_wrap_graph(graph), retriever=SimpleNamespace(chunks=chunks))


def test_long_term_financial_investments_tt99_and_tt200():
    tt99_svc = _build_standard_service(
        "tt99",
        "DGW",
        [
            ("balance", "260", "Đầu tư tài chính dài hạn", 36259250864, "36.259.250.864"),
            ("balance", "130", "Phải thu ngắn hạn", 1200000, "1.200.000"),
            ("balance", "220", "Tài sản cố định", 5500000, "5.500.000"),
            ("balance", "240", "Bất động sản đầu tư", 2000000, "2.000.000"),
            ("balance", "270", "Tài sản dài hạn khác", 3000000, "3.000.000"),
            ("balance", "310", "Nợ ngắn hạn", 4000000, "4.000.000"),
            ("balance", "330", "Nợ dài hạn", 1000000, "1.000.000"),
            ("income", "21", "Lãi/lỗ bán, thanh lý BĐSĐT", 500000, "500.000"),
        ],
    )
    ans = factual_answer(tt99_svc, "đầu tư tài chính dài hạn của DGW là bao nhiêu", "report")
    assert ans is not None and ans.mode == "structured"
    assert "36.259.250.864 VND" in ans.answer
    assert "[1]" in ans.answer

    for q, expected in [
        ("phải thu ngắn hạn của DGW là bao nhiêu", "1.200.000 VND"),
        ("tài sản cố định của DGW là bao nhiêu", "5.500.000 VND"),
        ("bất động sản đầu tư của DGW là bao nhiêu", "2.000.000 VND"),
        ("tài sản dài hạn khác của DGW là bao nhiêu", "3.000.000 VND"),
        ("nợ ngắn hạn của DGW là bao nhiêu", "4.000.000 VND"),
        ("nợ dài hạn của DGW là bao nhiêu", "1.000.000 VND"),
        ("lãi/lỗ bán, thanh lý bất động sản đầu tư của DGW là bao nhiêu", "500.000 VND"),
    ]:
        res = factual_answer(tt99_svc, q, "report")
        assert res is not None and res.mode == "structured", q
        assert expected in res.answer, (q, res.answer)

    tt200_svc = _build_standard_service(
        "tt200",
        "ABC",
        [("balance", "250", "Đầu tư tài chính dài hạn", 987654321, "987.654.321")],
    )
    ans_200 = factual_answer(tt200_svc, "đầu tư tài chính dài hạn của ABC là bao nhiêu", "report")
    assert ans_200 is not None and ans_200.mode == "structured"
    assert "987.654.321 VND" in ans_200.answer
