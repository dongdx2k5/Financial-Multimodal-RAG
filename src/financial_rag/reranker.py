"""Local ONNX / CPU and remote Colab reranker dispatcher.

Offloads Cross-Encoder reranking from Google Colab Tesla T4 GPU VRAM onto local
ONNX Runtime (CPUExecutionProvider) or local CPU scoring so 100% of T4 VRAM can
stay dedicated to the QA LLM / VLM.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import numpy as np

from .text_utils import fold

logger = logging.getLogger(__name__)

RerankBackend = Literal["none", "onnx", "cpu", "colab_gpu"]


class RerankError(RuntimeError):
    """Raised when the configured reranker backend cannot score passages."""


def effective_rerank_backend(settings: Any) -> RerankBackend:
    """Resolve active reranker backend while keeping backward compatibility with colab_rerank_enabled."""
    if settings is None:
        return "none"
    configured = str(getattr(settings, "rerank_backend", "none") or "none").strip().lower()
    if configured == "onnx":
        return "onnx"
    if configured == "cpu":
        return "cpu"
    if configured == "colab_gpu":
        return "colab_gpu" if getattr(settings, "colab_gpu_url", None) else "none"
    if getattr(settings, "colab_rerank_enabled", False) and getattr(settings, "colab_gpu_url", None):
        return "colab_gpu"
    return "none"


def effective_rerank_candidates(settings: Any, top_k: int) -> int:
    if settings is None:
        return max(top_k, 20)
    explicit = getattr(settings, "rerank_candidates", None)
    legacy = getattr(settings, "colab_rerank_candidates", 20)
    chosen = legacy if (explicit in (None, 20) and legacy not in (None, 20)) else (explicit or legacy or 20)
    return max(top_k, int(chosen))


def _resolve_onnx_artifacts(model_path_str: str | None) -> tuple[Path, Path | None]:
    if not model_path_str or not model_path_str.strip():
        raise RerankError(
            "Thiếu RERANK_MODEL_PATH trỏ tới file .onnx hoặc thư mục chứa model.onnx để chạy ONNX CPU reranker."
        )
    target = Path(model_path_str.strip())
    if target.is_file():
        tok_candidate = target.parent / "tokenizer.json"
        if not tok_candidate.is_file() and target.parent.name == "onnx":
            parent_tok = target.parent.parent / "tokenizer.json"
            if parent_tok.is_file():
                tok_candidate = parent_tok
        return target, (tok_candidate if tok_candidate.is_file() else None)

    if target.is_dir():
        candidates = (
            target / "model_quantized.onnx",
            target / "model.onnx",
            target / "onnx" / "model_quantized.onnx",
            target / "onnx" / "model.onnx",
        )
        onnx_file = next((p for p in candidates if p.is_file() and p.stat().st_size > 0), None)
        if onnx_file is None:
            found = sorted(target.glob("**/*.onnx"))
            onnx_file = found[0] if found else None
        if onnx_file is None:
            raise RerankError(f"Không tìm thấy file .onnx trong thư mục RERANK_MODEL_PATH: {target}")
        tok_file = target / "tokenizer.json"
        return onnx_file, (tok_file if tok_file.is_file() else None)

    raise RerankError(f"Đường dẫn RERANK_MODEL_PATH không tồn tại: {target}")


class OnnxCpuReranker:
    """Thread-safe local ONNX Runtime Cross-Encoder running strictly on CPUExecutionProvider."""

    def __init__(self, model_path: str, *, max_length: int = 512, batch_size: int = 16):
        self.model_path = model_path
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self._lock = Lock()
        self._session: Any = None
        self._tokenizer: Any = None
        self._tokenizer_kind: Literal["hf_tokenizers", "transformers"] | None = None

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return
            onnx_file, tok_file = _resolve_onnx_artifacts(self.model_path)
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RerankError("Cần cài đặt onnxruntime để chạy ONNX CPU reranker cục bộ.") from exc

            sess_opts = ort.SessionOptions()
            if hasattr(ort, "GraphOptimizationLevel"):
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                session = ort.InferenceSession(
                    str(onnx_file.resolve()),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                raise RerankError(f"Không thể khởi tạo ONNX CPU reranker ({onnx_file}): {exc}") from exc

            tokenizer = None
            tok_kind: Literal["hf_tokenizers", "transformers"] | None = None
            if tok_file is not None:
                try:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(tok_file))
                    tok.enable_truncation(max_length=self.max_length)
                    tok.enable_padding(pad_id=0, pad_token="<pad>")
                    tokenizer = tok
                    tok_kind = "hf_tokenizers"
                except ImportError:
                    pass
                except (RuntimeError, ValueError, TypeError, OSError) as exc:
                    logger.debug("tokenizers.Tokenizer load fallback (%s): %s", tok_file, exc)

            if tokenizer is None:
                try:
                    from transformers import AutoTokenizer

                    tok_dir = tok_file.parent if tok_file is not None else onnx_file.parent
                    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
                    tok_kind = "transformers"
                except (ImportError, RuntimeError, ValueError, TypeError, OSError) as exc:
                    raise RerankError(
                        "Cần có tokenizer.json (thư viện tokenizers) hoặc transformers AutoTokenizer đi kèm model ONNX."
                    ) from exc

            self._session = session
            self._tokenizer = tokenizer
            self._tokenizer_kind = tok_kind

    def _encode_batch(self, pairs: list[tuple[str, str]], input_names: set[str]) -> dict[str, np.ndarray]:
        if self._tokenizer_kind == "hf_tokenizers":
            encodings = self._tokenizer.encode_batch(pairs)
            input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)
            return feeds

        encoded = self._tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feeds = {}
        for name in input_names:
            if name in encoded:
                feeds[name] = np.asarray(encoded[name], dtype=np.int64)
            elif name == "token_type_ids" and "input_ids" in encoded:
                feeds[name] = np.zeros_like(np.asarray(encoded["input_ids"], dtype=np.int64))
        return feeds

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        self._ensure_loaded()
        input_names = {inp.name for inp in self._session.get_inputs()}
        pairs = [(query, p) for p in passages]
        all_scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            feeds = self._encode_batch(batch, input_names)
            outputs = self._session.run(None, feeds)
            logits = np.asarray(outputs[0], dtype=np.float64)
            if logits.ndim == 0:
                batch_scores = [float(logits)]
            elif logits.ndim == 1:
                batch_scores = [float(x) for x in logits.tolist()]
            elif logits.shape[-1] == 1:
                batch_scores = [float(x) for x in logits.reshape(-1).tolist()]
            else:
                # 2-class CrossEncoder uses index 1 (entailment/relevant) or index 0 depending on head;
                # standard 2-logit sequence classification puts positive class at index 1.
                col = 1 if logits.shape[-1] == 2 else 0
                batch_scores = [float(x) for x in logits[:, col].tolist()]
            all_scores.extend(batch_scores)
        return all_scores


def _lexical_cross_rerank_scores(query: str, passages: list[str]) -> list[float]:
    """Zero-dependency local CPU cross-scorer for Vietnamese financial passages."""
    if not passages:
        return []
    folded_q = fold(query)
    q_tokens = [tok for tok in re.findall(r"\w+", folded_q) if len(tok) >= 2]
    if not q_tokens:
        return [0.0 for _ in passages]
    q_unique = list(dict.fromkeys(q_tokens))
    q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
    q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", folded_q))

    folded_passages = [fold(p) for p in passages]
    passage_token_sets = [set(re.findall(r"\w+", fp)) for fp in folded_passages]
    n_docs = len(passages)
    idf: dict[str, float] = {}
    for tok in q_unique:
        df = sum(1 for tset in passage_token_sets if tok in tset)
        idf[tok] = math.log((n_docs + 1.0) / (df + 0.5)) + 1.0
    max_idf_sum = sum(idf.values()) or 1.0

    scores: list[float] = []
    for raw_p, fp, p_tset in zip(passages, folded_passages, passage_token_sets, strict=True):
        matched_idf = sum(idf[tok] for tok in q_unique if tok in p_tset)
        coverage = matched_idf / max_idf_sum
        bigram_bonus = (
            0.25 * (sum(1 for bg in q_bigrams if bg in fp) / len(q_bigrams))
            if q_bigrams
            else 0.0
        )
        exact_phrase_bonus = 0.20 if len(folded_q) >= 6 and folded_q in fp else 0.0
        year_bonus = 0.0
        if q_years:
            p_years = set(re.findall(r"\b(?:19|20)\d{2}\b", fp))
            if q_years & p_years:
                year_bonus = 0.12
        number_bonus = 0.05 if re.search(r"\d{2,}", raw_p) else 0.0
        toc_penalty = -0.50 if ("muc luc" in fp or ("noi dung" in fp and "trang" in fp and len(raw_p) < 250)) else 0.0
        scores.append(round(coverage + bigram_bonus + exact_phrase_bonus + year_bonus + number_bonus + toc_penalty, 6))
    return scores


_ONNX_CACHE: dict[str, OnnxCpuReranker] = {}
_CPU_CE_CACHE: dict[str, Any] = {}
_CACHE_LOCK = Lock()


def _get_cached_onnx_reranker(model_path: str) -> OnnxCpuReranker:
    with _CACHE_LOCK:
        inst = _ONNX_CACHE.get(model_path)
        if inst is None:
            inst = OnnxCpuReranker(model_path)
            _ONNX_CACHE[model_path] = inst
        return inst


def _try_local_cross_encoder_cpu(model_id: str, query: str, passages: list[str]) -> list[float] | None:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        return None
    with _CACHE_LOCK:
        model = _CPU_CE_CACHE.get(model_id)
        if model is None:
            model = CrossEncoder(model_id, device="cpu")
            _CPU_CE_CACHE[model_id] = model
    pairs = [(query, p) for p in passages]
    try:
        raw_scores = model.predict(pairs, batch_size=16)
    except TypeError:
        raw_scores = model.predict(pairs)
    raw_list = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)
    return [float(s) for s in raw_list]


def _rank_from_scores(scores: list[float], top_n: int | None) -> list[tuple[int, float]]:
    ordered = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
    if top_n is not None and top_n >= 0:
        ordered = ordered[:top_n]
    return [(idx, float(scores[idx])) for idx in ordered]


def rerank_dispatch(
    settings: Any,
    query: str,
    passages: list[str],
    top_n: int | None = None,
) -> list[tuple[int, float]]:
    """Run passage reranking on configured backend (local ONNX CPU, local CPU, or Colab GPU)."""
    if not passages or not query.strip():
        return []
    backend = effective_rerank_backend(settings)
    if backend == "none":
        return []

    model_path = (getattr(settings, "rerank_model_path", None) or "").strip() or None
    if backend == "onnx":
        reranker = _get_cached_onnx_reranker(model_path or "")
        scores = reranker.score_pairs(query, passages)
        return _rank_from_scores(scores, top_n)

    if backend == "cpu":
        if model_path:
            p = Path(model_path)
            if p.exists() and (p.suffix.lower() == ".onnx" or p.is_dir()):
                try:
                    scores = _get_cached_onnx_reranker(model_path).score_pairs(query, passages)
                    return _rank_from_scores(scores, top_n)
                except RerankError as exc:
                    logger.debug("ONNX path in cpu mode unavailable, trying CrossEncoder/lexical CPU: %s", exc)
            try:
                ce_scores = _try_local_cross_encoder_cpu(model_path, query, passages)
                if ce_scores is not None and len(ce_scores) == len(passages):
                    return _rank_from_scores(ce_scores, top_n)
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                logger.warning("Local CrossEncoder CPU failed (%s); using lightweight CPU financial scorer.", exc)
        scores = _lexical_cross_rerank_scores(query, passages)
        return _rank_from_scores(scores, top_n)

    from .colab_client import ColabGPUError, rerank_passages

    try:
        return rerank_passages(settings, query, passages, top_n=top_n)
    except ColabGPUError as exc:
        raise RerankError(str(exc)) from exc
