from financial_rag.graph import KnowledgeGraph
from financial_rag.models import Chunk
from financial_rag.retrieval import HybridRetriever


def test_cashflow_alias_avoids_contents(tmp_path):
    graph = KnowledgeGraph(tmp_path / "graph.json")
    retriever = HybridRetriever(tmp_path / "chunks.json", graph)
    retriever.upsert(
        [
            Chunk(
                id="toc",
                document_id="a",
                source="a.pdf",
                page=2,
                text="NỘI DUNG TRANG dòng tiền kinh doanh thuyết minh",
            ),
            Chunk(
                id="cash",
                document_id="a",
                source="a.pdf",
                page=11,
                text="Lưu chuyển tiền thuần từ hoạt động kinh doanh: (86.395.780.249) VND",
            ),
            Chunk(
                id="policy",
                document_id="a",
                source="a.pdf",
                page=24,
                text="Chính sách ghi nhận doanh thu kinh doanh",
            ),
        ]
    )
    result = retriever.search("Tại sao dòng tiền kinh doanh âm?", document_id="a")
    assert result[0].chunk_id == "cash"
    assert all(e.chunk_id != "toc" for e in result)


def test_policy_prefers_explanation_over_numeric_row(tmp_path):
    graph = KnowledgeGraph(tmp_path / "graph.json")
    retriever = HybridRetriever(tmp_path / "chunks.json", graph)
    retriever.upsert(
        [
            Chunk(
                id="row",
                document_id="a",
                source="a.pdf",
                page=10,
                text="Doanh thu bán hàng",
                financial_rows=[{"value": 100}],
            ),
            Chunk(
                id="policy",
                document_id="a",
                source="a.pdf",
                page=24,
                text="Doanh thu bán hàng được ghi nhận khi chuyển giao rủi ro và lợi ích.",
            ),
        ]
    )
    assert retriever.search("Điều kiện ghi nhận doanh thu bán hàng", document_id="a")[0].page == 24


def test_bilingual_vietnamese_query_matches_english_statement_chunk(tmp_path):
    graph = KnowledgeGraph(tmp_path / "graph.json")
    retriever = HybridRetriever(tmp_path / "chunks.json", graph)
    retriever.upsert(
        [
            Chunk(
                id="cf",
                document_id="en",
                source="en.pdf",
                page=5,
                text="CASH FLOW STATEMENT Net cash from financing activities (184,197,671,500)",
            ),
            Chunk(
                id="bs",
                document_id="en",
                source="en.pdf",
                page=3,
                text="STATEMENT OF FINANCIAL POSITION TOTAL RESOURCES 440 522,213,704,761",
            ),
        ]
    )
    hits = retriever.search("Tổng tài sản là bao nhiêu", document_id="en")
    assert hits and hits[0].page == 3


def test_graph_note_links_and_metric_hierarchy_boost_retrieval(tmp_path):
    from financial_rag.extraction import FinancialFactExtractor
    from financial_rag.ingestion import Chunker
    from financial_rag.models import Document, PageContent

    bs_page = PageContent(
        page=3,
        text=(
            "BÁO CÁO TÌNH HÌNH TÀI CHÍNH\n"
            "Tại ngày 31/12/2025\n"
            "Đơn vị: VND"
        ),
        width=595.0,
        height=841.0,
        words=[
            [305, 145, 323, 160, "Mã", 0, 0, 0],
            [338, 145, 362, 160, "Thuyết", 0, 0, 1],
            [402, 148, 453, 165, "31/12/2025", 0, 0, 2],
            [490, 148, 539, 165, "31/12/2024", 0, 0, 3],
            [75, 175, 220, 189, "Tài sản ngắn hạn", 0, 1, 0],
            [304, 175, 323, 188, "100", 0, 1, 1],
            [390, 175, 460, 188, "500.000.000", 0, 1, 2],
            [480, 175, 550, 188, "400.000.000", 0, 1, 3],
            [75, 200, 220, 214, "Hàng tồn kho", 0, 2, 0],
            [304, 200, 323, 213, "140", 0, 2, 1],
            [340, 200, 362, 213, "V.10", 0, 2, 2],
            [390, 200, 460, 213, "120.000.000", 0, 2, 3],
            [480, 200, 550, 213, "100.000.000", 0, 2, 4],
        ],
    )
    note_page = PageContent(
        page=15,
        text=(
            "BẢN THUYẾT MINH BÁO CÁO TÀI CHÍNH\n"
            "V.10 Hàng tồn kho\n"
            "Nguyên liệu vật liệu: 80.000.000 VND; Thành phẩm tồn kho: 40.000.000 VND."
        ),
        width=595.0,
        height=841.0,
    )
    doc = Document(id="note-doc", source="note.pdf", pages=[bs_page, note_page], year=2025)
    chunks = Chunker(900, 120).split(doc)
    facts = [f for c in chunks for f in FinancialFactExtractor().extract(c)]
    inv_facts = [f for f in facts if f.metric_code == "140"]
    assert inv_facts and inv_facts[0].note_ref == "V.10"

    graph = KnowledgeGraph(tmp_path / "graph.json")
    graph.add_document(doc, chunks, facts)

    explained_edges = [
        (u, v, d) for u, v, d in graph.graph.edges(data=True) if d.get("relation") == "EXPLAINED_BY"
    ]
    hierarchy_edges = [
        (u, v, d) for u, v, d in graph.graph.edges(data=True) if d.get("relation") == "SUB_ITEM_OF"
    ]
    assert len(explained_edges) >= 1
    assert any(
        u == "metric:hàng tồn kho" and v == "metric:tài sản ngắn hạn" for u, v, _ in hierarchy_edges
    )

    retriever = HybridRetriever(tmp_path / "chunks.json", graph)
    retriever.upsert(chunks)
    note_hits = retriever.search("Thuyết minh chi tiết hàng tồn kho", document_id="note-doc")
    assert note_hits and note_hits[0].page == 15

    subitem_hits = retriever.search("Tài sản ngắn hạn gồm những khoản mục nào", document_id="note-doc")
    assert any(h.page == 15 for h in subitem_hits[:2])


def test_note_reference_is_preserved_across_note_chunks(tmp_path):
    from financial_rag.graph import extract_note_links
    from financial_rag.ingestion import Chunker
    from financial_rag.models import Document, FinancialFact, PageContent

    doc = Document(
        id="long-note",
        source="long-note.pdf",
        pages=[
            PageContent(
                page=1,
                text=(
                    "BẢN THUYẾT MINH BÁO CÁO TÀI CHÍNH V.10 Hàng tồn kho "
                    + "Chi tiết nguyên liệu và thành phẩm. " * 18
                ),
            )
        ],
    )
    note_chunks = Chunker(size=70, overlap=10).split(doc)
    assert len(note_chunks) > 1
    assert {chunk.note_ref for chunk in note_chunks} == {"V.10"}

    fact = FinancialFact(
        id="inventory-fact",
        document_id=doc.id,
        chunk_id="statement-chunk",
        source=doc.source,
        page=1,
        metric="Hàng tồn kho",
        value=100.0,
        raw_value="100",
        confidence=0.9,
        note_ref="V.10",
    )
    links = extract_note_links(note_chunks, [fact])
    assert len(links) == len(note_chunks)
    assert {chunk_id for _, chunk_id, _ in links} == {chunk.id for chunk in note_chunks}


def test_graph_expand_context_pulls_linked_note_chunk_without_displacing_primary(tmp_path):
    from financial_rag.config import Settings
    from financial_rag.graph import KnowledgeGraph
    from financial_rag.models import Document, FinancialFact, PageContent
    from financial_rag.retrieval import HybridRetriever

    graph = KnowledgeGraph(tmp_path / "graph.json")
    table_chunk = Chunk(
        id="bs-inv",
        document_id="doc-v10",
        source="v10.pdf",
        page=3,
        text="Chỉ tiêu Hàng tồn kho mã số 140 thuyết minh V.10 số cuối năm 120.000.000",
        financial_rows=[{"metric": "Hàng tồn kho", "metric_code": "140", "note_ref": "V.10"}],
    )
    note_chunk = Chunk(
        id="note-v10",
        document_id="doc-v10",
        source="v10.pdf",
        page=18,
        text="V.10 Nguyên vật liệu và công cụ dụng cụ gồm bao bì sữa tươi và đường kính trắng.",
        note_ref="V.10",
    )
    unrelated_chunk = Chunk(
        id="other-c",
        document_id="doc-v10",
        source="v10.pdf",
        page=25,
        text="Chính sách khấu hao tài sản cố định hữu hình",
    )
    doc = Document(
        id="doc-v10",
        source="v10.pdf",
        pages=[
            PageContent(page=3, text=table_chunk.text),
            PageContent(page=18, text=note_chunk.text),
            PageContent(page=25, text=unrelated_chunk.text),
        ],
    )
    facts = [
        FinancialFact(
            id="f-140",
            document_id="doc-v10",
            chunk_id="bs-inv",
            source="v10.pdf",
            page=3,
            metric="Hàng tồn kho",
            metric_code="140",
            statement="balance",
            value=120_000_000.0,
            raw_value="120.000.000",
            confidence=0.95,
            note_ref="V.10",
        )
    ]
    chunks = [table_chunk, note_chunk, unrelated_chunk]
    graph.add_document(doc, chunks, facts)

    # Top_k=1 finds ONLY bs-inv lexically ("ma so 140"), and 1-hop graph expansion appends note-v10.
    retriever_on = HybridRetriever(
        tmp_path / "chunks.json",
        graph,
        colab_settings=Settings(data_dir=tmp_path, graph_expand_context=True),
    )
    retriever_on.upsert(chunks)
    hits_on = retriever_on.search("Chi tiết chỉ tiêu mã số 140 cuối năm", top_k=1, document_id="doc-v10")
    assert hits_on[0].chunk_id == "bs-inv"
    assert [h.chunk_id for h in hits_on] == ["bs-inv", "note-v10"]
    assert hits_on[1].score < hits_on[0].score

    # Disabling graph_expand_context returns only primary top_k hits.
    retriever_off = HybridRetriever(
        tmp_path / "chunks_off.json",
        graph,
        colab_settings=Settings(data_dir=tmp_path, graph_expand_context=False),
    )
    retriever_off.upsert(chunks)
    hits_off = retriever_off.search("Chi tiết chỉ tiêu mã số 140 cuối năm", top_k=1, document_id="doc-v10")
    assert [h.chunk_id for h in hits_off] == ["bs-inv"]

