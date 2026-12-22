from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data"
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_top_k: int = 5

    # Local OCR & Table Structure
    ocr_enabled: bool = False
    ocr_language: str = "vie+eng"
    tessdata_prefix: str | None = None
    tessdata_best_prefix: str | None = None
    ocr_backend: Literal["tesseract", "vietocr", "colab_gpu"] = "tesseract"
    ocr_fallback_to_tesseract: bool = True
    vietocr_weights: str | None = None
    ocr_detector_path: str | None = None
    table_backend: Literal["none", "slanet_plus", "colab_gpu"] = "none"
    table_model_path: str | None = None
    table_cell_ocr_fallback: bool = True

    # Document Layout Analysis (separated from OCR_DETECTOR_PATH)
    layout_backend: Literal["none", "heuristic", "yolo", "colab_gpu"] = "none"
    layout_model_path: str | None = None
    layout_format: Literal["auto", "yolov8_2class", "doclayout_yolo"] = "auto"
    chart_extraction_enabled: bool = True

    # Remote Google Colab T4+ GPU Inference API (local app keeps Web/SQLite DB)
    colab_gpu_url: str | None = None
    colab_api_token: str | None = None
    colab_qa_llm_enabled: bool = False
    colab_timeout: float = 120.0
    colab_lock_timeout: float = 45.0
    colab_rerank_timeout: float = 45.0
    colab_max_retries: int = 2
    colab_retry_backoff: float = 0.4
    colab_ocr_enabled: bool = False
    colab_embeddings_enabled: bool = False
    colab_table_pipeline_enabled: bool = False
    colab_table_engine: Literal["paddleocr_vl", "slanet_plus"] = "paddleocr_vl"
    colab_vlm_recovery_enabled: bool = False
    colab_chart_enabled: bool = True
    colab_ocr_workers: int = 2
    colab_ocr_dpi: int = 200
    colab_cache_tag: str | None = None
    # Reranker backend: none | onnx (local ONNX CPU) | cpu (local CPU) | colab_gpu
    rerank_backend: Literal["none", "onnx", "cpu", "colab_gpu"] = "none"
    rerank_model_path: str | None = None
    rerank_candidates: int = 20
    colab_rerank_enabled: bool = False
    colab_rerank_candidates: int = 20
    graph_expand_context: bool = True
    extract_structured_table_facts: bool = False
    colab_allow_http_local: bool = True

    # Knowledge Graph backend: networkx (local graph.json) | neo4j (Docker / AuraDB)
    graph_backend: Literal["networkx", "neo4j"] = "networkx"
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"

    # Relational / FTS / Vector storage backend: sqlite | postgres
    storage_backend: Literal["sqlite", "postgres"] = "sqlite"
    postgres_dsn: str | None = None
    embedding_dim: int | None = None

    # Optional API Bearer Authentication (empty/None disables auth for local UI)
    api_auth_token: str | None = None

    @property
    def llm_default_enabled(self) -> bool:
        return bool(self.colab_gpu_url and self.colab_qa_llm_enabled)

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


settings = Settings()
