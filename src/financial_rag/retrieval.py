import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .financial_tables import fold
from .graph import KnowledgeGraph
from .models import Chunk, Evidence
from .storage import atomic_json


class HybridRetriever:
    def __init__(self, chunks_path: Path, graph: KnowledgeGraph, *, store=None, colab_settings=None):
        self.chunks_path = chunks_path
        self.graph = graph
        self.store = store
        self.colab_settings = colab_settings
        self.chunks: list[Chunk] = []
        self.embeddings: dict[str, np.ndarray] = {}
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.load()

    def load(self) -> None:
        if self.store is not None:
            self.chunks = self.store.load_chunks()
            self.embeddings = {
                cid: np.asarray(vec, dtype=np.float32)
                for cid, vec in self.store.load_embeddings().items()
            }
        if not self.chunks and self.chunks_path.exists():
            raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self.chunks = [Chunk.model_validate(item) for item in raw]
            if self.store is not None and self.chunks:
                self.store.save_chunks(self.chunks)
        self._fit()

    def _fit(self) -> None:
        if not self.chunks:
            self.vectorizer, self.matrix = None, None
            return
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=50_000,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in self.chunks])

    def upsert(self, chunks: list[Chunk]) -> None:
        reports = {chunk.document_id for chunk in chunks}
        current = {chunk.id: chunk for chunk in self.chunks if chunk.document_id not in reports}
        current.update({chunk.id: chunk for chunk in chunks})
        self.chunks = list(current.values())
        if self.store is not None:
            self.store.save_chunks(chunks)
        else:
            self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.chunks_path, [chunk.model_dump() for chunk in self.chunks])
        self._fit()

    def upsert_embeddings(self, rows: list[tuple[str, str, list[float]]]) -> None:
        for cid, _, vec in rows:
            self.embeddings[cid] = np.asarray(vec, dtype=np.float32)
        if self.store is not None and rows:
            self.store.save_embeddings(rows)

    def remove_document(self, document_id: str) -> None:
        removed_ids = {c.id for c in self.chunks if c.document_id == document_id}
        for cid in removed_ids:
            self.embeddings.pop(cid, None)
        self.chunks = [chunk for chunk in self.chunks if chunk.document_id != document_id]
        if self.store is None and self.chunks_path.exists():
            atomic_json(self.chunks_path, [chunk.model_dump() for chunk in self.chunks])
        self._fit()

    def search(self, query: str, top_k: int = 5, document_id: str | None = None) -> list[Evidence]:
        if not self.chunks or self.vectorizer is None or self.matrix is None:
            return []
        from .answers import expand_query

        expanded = expand_query(query)
        for alias, full in {
            "dong tien kinh doanh": "luu chuyen tien thuan tu hoat dong kinh doanh",
            "dong tien dau tu": "luu chuyen tien thuan tu hoat dong dau tu",
            "dong tien tai chinh": "luu chuyen tien thuan tu hoat dong tai chinh",
        }.items():
            expanded = expanded.replace(alias, full)
        query_vector = self.vectorizer.transform([expanded])
        scores = (self.matrix @ query_vector.T).toarray().ravel()
        positions = {chunk.id: i for i, chunk in enumerate(self.chunks)}

        # Blend SQLite FTS5 BM25 lexical signal via reciprocal rank fusion when active.
        if self.store is not None:
            fts_hits = self.store.search_chunks_fts(
                query, document_id=document_id, limit=max(top_k * 3, 15)
            )
            if not fts_hits and expanded != query:
                fts_hits = self.store.search_chunks_fts(
                    expanded, document_id=document_id, limit=max(top_k * 3, 15)
                )
            for rank_idx, hit in enumerate(fts_hits):
                pos = positions.get(hit["chunk_id"])
                if pos is not None:
                    scores[pos] += 0.25 / (rank_idx + 1)

        # Blend Colab GPU dense embeddings similarity when configured and indexed.
        has_vector_store = self.store is not None and hasattr(self.store, "search_embeddings")
        if (
            self.colab_settings
            and getattr(self.colab_settings, "colab_embeddings_enabled", False)
            and getattr(self.colab_settings, "colab_gpu_url", None)
            and (self.embeddings or has_vector_store)
        ):
            try:
                from .colab_client import ColabGPUError, embed_texts

                q_vecs = embed_texts(self.colab_settings, [query])
                if q_vecs:
                    if has_vector_store:
                        vec_hits = self.store.search_embeddings(
                            q_vecs[0], document_id=document_id, limit=max(top_k * 3, 15)
                        )
                        for hit in vec_hits:
                            pos = positions.get(hit["chunk_id"])
                            if pos is not None and hit["score"] > 0:
                                scores[pos] += 0.40 * float(hit["score"])
                    else:
                        q_vec = np.asarray(q_vecs[0], dtype=np.float32)
                        q_norm = float(np.linalg.norm(q_vec))
                        if q_norm > 0:
                            for idx, chunk in enumerate(self.chunks):
                                c_vec = self.embeddings.get(chunk.id)
                                if c_vec is not None and c_vec.shape == q_vec.shape:
                                    c_norm = float(np.linalg.norm(c_vec))
                                    if c_norm > 0:
                                        cos = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                                        if cos > 0:
                                            scores[idx] += 0.40 * cos
            except ColabGPUError:
                pass

        policy_query = any(term in expanded for term in ["ghi nhan", "chinh sach", "dieu kien"])
        # Traverse matching Metric <- MEASURES - Fact -> SUPPORTED_BY -> Chunk edges.
        if not policy_query:
            query_words = set(fold(expanded).split())
            for target, boost in self.graph.metric_boost_chunks(
                query_words, document_id=document_id
            ).items():
                if target in positions:
                    scores[positions[target]] += boost
        if document_id:
            for i, chunk in enumerate(self.chunks):
                if chunk.document_id != document_id:
                    scores[i] = 0
        for i, chunk in enumerate(self.chunks):
            if policy_query and chunk.financial_rows:
                scores[i] *= 0.1
            compact = fold(chunk.text).replace(" ", "")
            if "noidungtrang" in compact and "thuyetminh" in compact:
                scores[i] = 0  # A table of contents is not evidence of financial performance.
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            Evidence(
                chunk_id=self.chunks[index].id,
                source=self.chunks[index].source,
                page=self.chunks[index].page,
                text=self.chunks[index].text,
                score=float(scores[index]),
                graph_facts=self.graph.facts_for_chunk(self.chunks[index].id),
                document_id=self.chunks[index].document_id,
                source_url=f"/documents/{self.chunks[index].document_id}/file#page={self.chunks[index].page}",
                bbox=self.chunks[index].bbox,
                extraction_method=self.chunks[index].extraction_method,
            )
            for index in indices
            if scores[index] > 0
        ]
