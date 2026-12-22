"""Google Colab T4/L4/A100 GPU Inference Worker for Multimodal RAG Financial.

Run this server inside Google Colab and expose it via HTTPS tunnel (e.g. cloudflared)
to handle heavy GPU tasks while keeping Web UI, SQLite/FTS5 DB, and Decimal calculator
safely on the user's local machine.
"""

from __future__ import annotations

import base64
import gc
import hmac
import io
import json
import logging
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Colab GPU Worker — Multimodal RAG Financial", version="0.2.0")

API_TOKEN = os.environ.get("COLAB_API_TOKEN", "").strip()
VLM_MODEL_ID = os.environ.get("COLAB_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
QA_LLM_MODEL_ID = os.environ.get("COLAB_QA_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()
PADDLE_VL_MODEL_ID = os.environ.get("COLAB_PADDLE_VL_MODEL", "PaddlePaddle/PaddleOCR-VL-1.8")
EMBED_MODEL_ID = os.environ.get("COLAB_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL_ID = os.environ.get("COLAB_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
TABLE_ENGINE = os.environ.get("COLAB_TABLE_ENGINE", "paddleocr_vl").strip().lower() or "paddleocr_vl"
PADDLE_VL_MAX_PIXELS = max(65536, int(os.environ.get("COLAB_PADDLE_VL_MAX_PIXELS", "600000")))
PADDLE_VL_MAX_SIDE = max(512, int(os.environ.get("COLAB_PADDLE_VL_MAX_SIDE", "1280")))
PADDLE_VL_MAX_TOKENS = max(256, int(os.environ.get("COLAB_PADDLE_VL_MAX_TOKENS", "1536")))
PADDLE_VL_TABLE_TIMEOUT = max(10.0, float(os.environ.get("COLAB_PADDLE_VL_TABLE_TIMEOUT", "45")))
PADDLE_VL_PAGE_BUDGET = max(15.0, float(os.environ.get("COLAB_PADDLE_VL_PAGE_BUDGET", "75")))
OFFLOAD_IDLE_MODELS = os.environ.get("COLAB_OFFLOAD_IDLE_MODELS", "true").lower() in {"1", "true", "yes"}
USE_4BIT = os.environ.get("COLAB_4BIT", "true").lower() in {"1", "true", "yes"}
QA_4BIT = os.environ.get("COLAB_QA_4BIT", "true").lower() in {"1", "true", "yes"}

_STATE: dict[str, Any] = {
    "qa_llm": None,
    "qa_tokenizer": None,
    "qa_llm_id": None,
    "vlm": None,
    "processor": None,
    "paddle_vl": None,
    "paddle_processor": None,
    "embedder": None,
    "reranker": None,
    "ocr": None,
    "doclayout": None,
    "slanet": None,
    "vietocr": None,
    "vietocr_error": None,
}
_GPU_LOCK = threading.Lock()
VIETOCR_BATCH_SIZE = max(1, int(os.environ.get("COLAB_VIETOCR_BATCH_SIZE", "32")))

_VIETOCR_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐ"
    "eEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnN"
    "oOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStT"
    "uUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ"
    "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)
_VIETOCR_GDRIVE_IDS = {
    "vgg_transformer": "13327Y1tz1ohsm5YZMyXVMPIOjoOA0OaA",
    "vgg_seq2seq": "1nTHFctjpGY6r0e_819z2_a2aB33144aD",
}


def verify_auth(authorization: str | None = Header(default=None)):
    if not API_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=403, detail="Invalid COLAB_API_TOKEN")


class SynthesizeRequest(BaseModel):
    question: str
    evidence: str


class IntentRequest(BaseModel):
    question: str
    metrics: list[dict[str, str]]


class EmbedRequest(BaseModel):
    texts: list[str]


class RerankRequest(BaseModel):
    query: str
    passages: list[str]
    top_n: int | None = None


class ImageRequest(BaseModel):
    image_base64: str
    dpi: int = 200
    title: str = ""


class TargetRowSpec(BaseModel):
    metric_code: str
    metric: str
    period_label: str | None = None
    current_raw_value: str | None = None


class TableVerifyRowsRequest(BaseModel):
    image_base64: str
    rows: list[TargetRowSpec]
    statement: str | None = None


class FormulaFactCandidate(BaseModel):
    var: str
    fact_id: str
    metric: str
    metric_code: str | None = None
    statement: str | None = None
    period_label: str | None = None
    unit: str | None = None
    scope: str = "unknown"
    quality: str = "unverified"


class PlanFormulaRequest(BaseModel):
    question: str
    facts: list[FormulaFactCandidate]


def _gpu_info() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False, "name": "CPU"}
        free, total = torch.cuda.mem_get_info(0)
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "vram_free_gb": round(free / 1024**3, 2),
            "vram_total_gb": round(total / 1024**3, 2),
        }
    except ImportError:
        return {"available": False, "name": "unknown"}


def _release_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _release_state_model(slot: str) -> None:
    model_obj = _STATE.get(slot)
    if model_obj is None:
        return
    _STATE[slot] = None
    if slot == "vlm":
        _STATE["processor"] = None
    elif slot == "qa_llm":
        _STATE["qa_tokenizer"] = None
        _STATE["qa_llm_id"] = None
    elif slot == "paddle_vl":
        _STATE["paddle_processor"] = None
    del model_obj


def _ensure_vram_budget(min_free_gb: float = 3.5, *, keep: set[str] | None = None) -> list[str]:
    offload_enabled = os.environ.get(
        "COLAB_OFFLOAD_IDLE_MODELS", "true" if OFFLOAD_IDLE_MODELS else "false"
    ).lower() in {"1", "true", "yes"}
    if not offload_enabled:
        return []
    gpu = _gpu_info()
    if not gpu.get("available"):
        return []
    free_gb = float(gpu.get("vram_free_gb") or 0.0)
    if free_gb >= min_free_gb:
        return []
    keep_set = keep or set()
    evicted: list[str] = []
    for slot in ("qa_llm", "vlm", "paddle_vl", "doclayout", "vietocr", "reranker", "embedder"):
        if slot in keep_set or _STATE.get(slot) is None:
            continue
        _release_state_model(slot)
        evicted.append(slot)
        _release_cuda_cache()
        if float(_gpu_info().get("vram_free_gb") or 0.0) >= min_free_gb:
            break
    if evicted:
        logging.getLogger(__name__).info("VRAM budget evicted idle models: %s", ", ".join(evicted))
    return evicted


def _get_vlm():
    if _STATE["vlm"] is not None:
        return _STATE["vlm"], _STATE["processor"]
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    _ensure_vram_budget(min_free_gb=5.0, keep={"vlm"})
    kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": torch.float16}
    if USE_4BIT:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    processor = AutoProcessor.from_pretrained(VLM_MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_MODEL_ID, **kwargs)
    model.eval()
    _STATE["vlm"] = model
    _STATE["processor"] = processor
    return model, processor


def _active_qa_model_id() -> str:
    raw = os.environ.get("COLAB_QA_LLM_MODEL")
    return raw.strip() if raw is not None else QA_LLM_MODEL_ID


def _get_qa_llm():
    qa_model_id = _active_qa_model_id()
    if not qa_model_id:
        return None, None, ""
    if (
        _STATE["qa_llm"] is not None
        and _STATE["qa_tokenizer"] is not None
        and _STATE.get("qa_llm_id") in (None, qa_model_id)
    ):
        return _STATE["qa_llm"], _STATE["qa_tokenizer"], qa_model_id
    if _STATE["qa_llm"] is not None and _STATE.get("qa_llm_id") != qa_model_id:
        _release_state_model("qa_llm")
        _release_cuda_cache()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _ensure_vram_budget(min_free_gb=9.0, keep={"qa_llm"})
    use_cuda = bool(_gpu_info().get("available"))
    use_4bit = os.environ.get("COLAB_QA_4BIT", "true" if QA_4BIT else "false").lower() in {
        "1",
        "true",
        "yes",
    }
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.float16 if use_cuda else torch.float32,
    }
    if use_cuda:
        kwargs["device_map"] = "auto"
        if use_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
    tokenizer = AutoTokenizer.from_pretrained(qa_model_id)
    model = AutoModelForCausalLM.from_pretrained(qa_model_id, **kwargs)
    if hasattr(model, "eval"):
        model.eval()
    _STATE["qa_llm"] = model
    _STATE["qa_tokenizer"] = tokenizer
    _STATE["qa_llm_id"] = qa_model_id
    return model, tokenizer, qa_model_id


def _run_qa_llm(messages: list[dict[str, Any]], *, max_new_tokens: int = 450) -> tuple[str, str]:
    qa_model_id = _active_qa_model_id()
    if not qa_model_id:
        return _run_vlm(messages, max_new_tokens=max_new_tokens), VLM_MODEL_ID
    import torch

    _ensure_vram_budget(min_free_gb=2.5, keep={"qa_llm"})
    model, tokenizer, model_id = _get_qa_llm()
    assert model is not None and tokenizer is not None
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    inputs = tokenizer([text], return_tensors="pt")
    target_device = getattr(model, "device", None)
    if target_device is not None and hasattr(inputs, "to"):
        inputs = inputs.to(target_device)
    try:
        try:
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            _release_cuda_cache()
            _ensure_vram_budget(min_free_gb=999.0, keep={"qa_llm"})
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
        trimmed = generated[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(trimmed, skip_special_tokens=True).strip(), model_id
    finally:
        del inputs
        _release_cuda_cache()


def _get_paddle_vl():
    if _STATE["paddle_vl"] is not None and _STATE["paddle_processor"] is not None:
        return _STATE["paddle_vl"], _STATE["paddle_processor"]
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _ensure_vram_budget(min_free_gb=5.0, keep={"paddle_vl", "doclayout", "vietocr"})
    model_id = os.environ.get("COLAB_PADDLE_VL_MODEL", PADDLE_VL_MODEL_ID).strip() or PADDLE_VL_MODEL_ID
    use_cuda = bool(_gpu_info().get("available"))
    dtype = torch.float16 if use_cuda else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = None
    last_exc: Exception | None = None
    for attn_impl in ("sdpa", "eager"):
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
            break
        except (ImportError, NotImplementedError, RuntimeError, ValueError, TypeError) as exc:
            last_exc = exc
    if model is None:
        assert last_exc is not None
        raise last_exc
    if use_cuda and hasattr(model, "to"):
        model = model.to("cuda")
    if hasattr(model, "eval"):
        model.eval()
    _STATE["paddle_vl"] = model
    _STATE["paddle_processor"] = processor
    return model, processor


def _get_embedder():
    if _STATE["embedder"] is not None:
        return _STATE["embedder"]
    import torch
    from sentence_transformers import SentenceTransformer

    _ensure_vram_budget(min_free_gb=2.5, keep={"embedder"})
    device = "cuda" if _gpu_info().get("available") else "cpu"
    kwargs: dict[str, Any] = {"device": device}
    if device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    try:
        model = SentenceTransformer(EMBED_MODEL_ID, **kwargs)
    except TypeError:
        model = SentenceTransformer(EMBED_MODEL_ID, device=device)
    if device == "cuda" and hasattr(model, "half"):
        try:
            model = model.half()
        except (RuntimeError, TypeError, AttributeError):
            pass
    _STATE["embedder"] = model
    return model


class _TransformersReranker:
    def __init__(self, tokenizer, model, device: str):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[float]:
        import torch

        scores: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits
            flat = logits.view(-1) if logits.ndim == 1 or logits.shape[-1] == 1 else logits[:, 0]
            scores.extend(float(x) for x in flat.float().cpu().tolist())
        return scores


def _get_reranker():
    if _STATE["reranker"] is not None:
        return _STATE["reranker"]

    model_id = os.environ.get("COLAB_RERANK_MODEL", RERANK_MODEL_ID)
    _ensure_vram_budget(min_free_gb=2.5, keep={"reranker"})
    device = "cuda" if _gpu_info().get("available") else "cpu"
    try:
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, Any] = {"device": device}
        if device == "cuda":
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        try:
            model = CrossEncoder(model_id, **kwargs)
        except TypeError:
            model = CrossEncoder(model_id, device=device)
        if device == "cuda" and hasattr(model, "model") and hasattr(model.model, "half"):
            try:
                model.model = model.model.half()
            except (RuntimeError, TypeError, AttributeError):
                pass
    except ImportError:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        seq_model = AutoModelForSequenceClassification.from_pretrained(model_id, torch_dtype=dtype)
        if device == "cuda" and hasattr(seq_model, "to"):
            seq_model = seq_model.to("cuda")
        if hasattr(seq_model, "eval"):
            seq_model.eval()
        model = _TransformersReranker(tokenizer, seq_model, device)
    _STATE["reranker"] = model
    return model


def _run_vlm(messages: list[dict[str, Any]], *, images=None, max_new_tokens: int = 512) -> str:
    import torch

    _ensure_vram_budget(min_free_gb=3.5, keep={"vlm"})
    model, processor = _get_vlm()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    proc_kwargs: dict[str, Any] = {"text": [text], "padding": True, "return_tensors": "pt"}
    if images is not None:
        proc_kwargs["images"] = images
    inputs = processor(**proc_kwargs).to(model.device)
    try:
        try:
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            _release_cuda_cache()
            _ensure_vram_budget(min_free_gb=999.0, keep={"vlm"})
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = generated[0][inputs["input_ids"].shape[1] :]
        return processor.decode(trimmed, skip_special_tokens=True).strip()
    finally:
        del inputs
        _release_cuda_cache()


def _get_doclayout():
    if _STATE["doclayout"] is not None:
        return _STATE["doclayout"]
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download

    repo_id = os.environ.get("COLAB_DOCLAYOUT_REPO", "juliozhao/DocLayout-YOLO-DocStructBench")
    filename = os.environ.get(
        "COLAB_DOCLAYOUT_FILE", "doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    weights = hf_hub_download(repo_id=repo_id, filename=filename)
    model = YOLOv10(weights)
    _STATE["doclayout"] = model
    return model


def _get_slanet():
    if _STATE["slanet"] is not None:
        return _STATE["slanet"]
    from rapid_table import ModelType, RapidTable, RapidTableInput

    engine = RapidTable(RapidTableInput(model_type=ModelType.SLANETPLUS, use_ocr=False))
    _STATE["slanet"] = engine
    return engine


def _build_vietocr_config(arch: str, weights_path: str, device: str) -> dict[str, Any]:
    """Build VietOCR inference config offline without calling vocr.vn."""
    base: dict[str, Any] = {
        "vocab": _VIETOCR_VOCAB,
        "device": device,
        "weights": weights_path,
        "backbone": "vgg19_bn",
        "cnn": {
            "pretrained": False,
            "ss": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "ks": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "hidden": 256,
        },
        "dataset": {"image_height": 32, "image_min_width": 32, "image_max_width": 512},
        "predictor": {"beamsearch": False},
        "quiet": True,
    }
    if arch == "vgg_seq2seq":
        base["seq_modeling"] = "seq2seq"
        base["transformer"] = {
            "encoder_hidden": 256,
            "decoder_hidden": 256,
            "img_channel": 256,
            "decoder_embedded": 256,
            "dropout": 0.1,
        }
    elif arch == "vgg_transformer":
        base["seq_modeling"] = "transformer"
        base["transformer"] = {
            "d_model": 256,
            "nhead": 8,
            "num_encoder_layers": 6,
            "num_decoder_layers": 6,
            "dim_feedforward": 2048,
            "max_seq_length": 1024,
            "pos_dropout": 0.1,
            "trans_dropout": 0.1,
        }
    else:
        raise ValueError(f"Unsupported VietOCR arch: {arch}")
    return base


def _is_ssl_cert_error(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    while cur is not None:
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        if isinstance(cur, ssl.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(cur):
            return True
        cur = cur.__cause__ or getattr(cur, "reason", None)
    return "CERTIFICATE_VERIFY_FAILED" in str(exc)


def _download_vocr_weights(arch: str, part_path: Path) -> None:
    url = f"https://vocr.vn/data/vietocr/{arch}.pth"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        resp_ctx = urllib.request.urlopen(req, timeout=120)
    except (ssl.SSLError, urllib.error.URLError) as exc:
        if not _is_ssl_cert_error(exc):
            raise
        logging.getLogger(__name__).warning(
            "TLS verify failed for %s (%s); retrying with unverified SSL context.", url, exc
        )
        unverified = ssl._create_unverified_context()
        resp_ctx = urllib.request.urlopen(req, timeout=120, context=unverified)
    with resp_ctx as resp, open(part_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _resolve_vietocr_weights(arch: str) -> str:
    explicit = os.environ.get("COLAB_VIETOCR_WEIGHTS", "").strip()
    if explicit:
        explicit_path = Path(explicit)
        if explicit_path.is_file() and explicit_path.stat().st_size > 0:
            return str(explicit_path)

    cache_dir = Path(os.environ.get("COLAB_VIETOCR_CACHE_DIR", "/tmp/vietocr_weights"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{arch}.pth"
    if target.is_file() and target.stat().st_size >= 1_000_000:
        return str(target)

    part = cache_dir / f"{arch}.pth.part"
    errors: list[str] = []

    hf_repo = os.environ.get("COLAB_VIETOCR_HF_REPO", "").strip()
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=hf_repo, filename=f"{arch}.pth")
            dl_path = Path(downloaded)
            if dl_path.is_file() and dl_path.stat().st_size >= 1_000_000:
                return str(dl_path)
            errors.append(f"HF {hf_repo}: invalid weight file")
        except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
            errors.append(f"HF {hf_repo}: {exc}")

    gdrive_id = _VIETOCR_GDRIVE_IDS.get(arch)
    if gdrive_id:
        try:
            import gdown

            part.unlink(missing_ok=True)
            gdown.download(id=gdrive_id, output=str(part), quiet=True)
            if part.is_file() and part.stat().st_size >= 1_000_000:
                os.replace(part, target)
                return str(target)
            errors.append(f"gdown {gdrive_id}: downloaded file missing or too small")
        except Exception as exc:  # noqa: BLE001 - gdown/requests raise custom exceptions; fall back to vocr.vn
            errors.append(f"gdown {gdrive_id}: {exc}")
        finally:
            part.unlink(missing_ok=True)

    try:
        part.unlink(missing_ok=True)
        _download_vocr_weights(arch, part)
        if part.is_file() and part.stat().st_size >= 1_000_000:
            os.replace(part, target)
            return str(target)
        errors.append("vocr.vn: downloaded file missing or too small")
    except (OSError, RuntimeError, ValueError, TypeError, urllib.error.URLError, ssl.SSLError) as exc:
        errors.append(f"vocr.vn: {exc}")
    finally:
        part.unlink(missing_ok=True)

    raise RuntimeError(f"Không tải được weights VietOCR ({arch}): " + "; ".join(errors))


def _get_vietocr():
    if _STATE["vietocr"] is not None:
        return _STATE["vietocr"]
    if _STATE["vietocr_error"] is not None:
        raise RuntimeError(_STATE["vietocr_error"])
    try:
        from vietocr.tool.predictor import Predictor

        arch = os.environ.get("COLAB_VIETOCR_ARCH", "vgg_transformer")
        device = "cuda:0" if _gpu_info().get("available") else "cpu"
        weights_path = _resolve_vietocr_weights(arch)
        cfg: Any = _build_vietocr_config(arch, weights_path, device)
        try:
            from vietocr.tool.config import Cfg

            cfg = Cfg(cfg)
        except (ImportError, AttributeError, TypeError, ValueError, KeyError) as exc:
            logging.getLogger(__name__).debug("Using plain dict for VietOCR config: %s", exc)
        predictor = Predictor(cfg)
        _STATE["vietocr"] = predictor
        return predictor
    except Exception as exc:
        _STATE["vietocr_error"] = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(_STATE["vietocr_error"]) from exc


def _box_xyxy(raw_box: Any) -> list[float]:
    import numpy as np

    arr = np.asarray(raw_box, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return [
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 0].max()),
            float(arr[:, 1].max()),
        ]
    flat = arr.ravel().tolist()
    if len(flat) == 8:
        xs = flat[0::2]
        ys = flat[1::2]
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
    return [float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])]


def _get_rapidocr(*, force_cpu: bool = False):
    if _STATE["ocr"] is not None and not force_cpu:
        return _STATE["ocr"]
    from rapidocr import RapidOCR

    use_cuda = (
        not force_cpu
        and os.environ.get("COLAB_RAPIDOCR_CUDA", "false").lower() in {"1", "true", "yes"}
        and _gpu_info().get("available")
    )
    if use_cuda:
        try:
            _STATE["ocr"] = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": True})
            return _STATE["ocr"]
        except (ImportError, RuntimeError, ValueError, TypeError, OSError) as exc:
            logging.getLogger(__name__).debug("RapidOCR CUDA init fallback: %s", exc)
    _STATE["ocr"] = RapidOCR()
    return _STATE["ocr"]


def _run_rapidocr_det_boxes(image) -> list[list[float]] | None:
    """Run RapidOCR text detection only, skipping redundant PP-OCR recognition."""
    import numpy as np

    def _extract_boxes(res) -> list[list[float]]:
        raw_boxes = res[0] if isinstance(res, tuple) else getattr(res, "boxes", None)
        if raw_boxes is None:
            return []
        return [_box_xyxy(box) for box in raw_boxes]

    bgr = np.asarray(image)[:, :, ::-1]
    ocr = _get_rapidocr()
    retried_cpu = False
    try:
        result = ocr(bgr, use_det=True, use_cls=False, use_rec=False)
    except TypeError:
        return None
    except (RuntimeError, OSError, ValueError, AttributeError) as exc:
        logging.getLogger(__name__).warning("RapidOCR det fallback to CPU (%s)", exc)
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        retried_cpu = True
        try:
            result = ocr(bgr, use_det=True, use_cls=False, use_rec=False)
        except TypeError:
            return None
    boxes = _extract_boxes(result)
    if not boxes and not retried_cpu and float(bgr.std()) >= 5.0:
        logging.getLogger(__name__).warning(
            "RapidOCR det returned 0 boxes on non-blank page; resetting RapidOCR on CPU."
        )
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        try:
            result = ocr(bgr, use_det=True, use_cls=False, use_rec=False)
            boxes = _extract_boxes(result)
        except TypeError:
            return None
    return boxes


def _predict_vietocr_batch(predictor, crops: list[Any], batch_size: int = VIETOCR_BATCH_SIZE) -> list[str]:
    """Recognize cropped line images in batches for much faster GPU throughput."""
    if not crops:
        return []
    out: list[str] = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        if hasattr(predictor, "predict_batch"):
            try:
                res = predictor.predict_batch(batch)
                if isinstance(res, tuple) and len(res) >= 1:
                    res = res[0]
                if len(res) == len(batch):
                    out.extend(str(item or "").strip() for item in res)
                    continue
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                logging.getLogger(__name__).debug("VietOCR predict_batch fallback: %s", exc)
        for crop in batch:
            out.append(str(predictor.predict(crop) or "").strip())
    return out


def _run_rapidocr_lines(image) -> list[dict[str, Any]]:
    import numpy as np

    def _extract_lines(res) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if isinstance(res, tuple):
            raw_items = res[0] if res[0] is not None else []
            for item in raw_items:
                if len(item) >= 3:
                    out.append(
                        {
                            "text": str(item[1]),
                            "bbox": np.asarray(item[0], dtype=float).tolist(),
                            "confidence": float(item[2]) if item[2] is not None else None,
                        }
                    )
            return out
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        for box, txt, score in zip(
            [] if boxes is None else list(boxes),
            [] if txts is None else list(txts),
            [] if scores is None else list(scores),
            strict=False,
        ):
            out.append(
                {
                    "text": str(txt),
                    "bbox": np.asarray(box, dtype=float).tolist(),
                    "confidence": float(score) if score is not None else None,
                }
            )
        return out

    bgr = np.asarray(image)[:, :, ::-1]
    ocr = _get_rapidocr()
    retried_cpu = False
    try:
        result = ocr(bgr)
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as exc:
        logging.getLogger(__name__).warning("RapidOCR lines fallback to CPU (%s)", exc)
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        retried_cpu = True
        result = ocr(bgr)
    lines = _extract_lines(result)
    if not lines and not retried_cpu and float(bgr.std()) >= 5.0:
        logging.getLogger(__name__).warning(
            "RapidOCR lines returned 0 items on non-blank page; resetting RapidOCR on CPU."
        )
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        lines = _extract_lines(ocr(bgr))
    return lines


@app.get("/health", dependencies=[Depends(verify_auth)])
def health() -> dict[str, Any]:
    gpu = _gpu_info()
    active_table_engine = (
        os.environ.get("COLAB_TABLE_ENGINE", TABLE_ENGINE).strip().lower() or TABLE_ENGINE
    )
    active_paddle_vl = os.environ.get("COLAB_PADDLE_VL_MODEL", PADDLE_VL_MODEL_ID)
    return {
        "status": "ok",
        "gpu": gpu,
        "table_engine": active_table_engine,
        "models": {
            "qa_llm": _active_qa_model_id() or VLM_MODEL_ID,
            "vlm": VLM_MODEL_ID,
            "paddle_vl": active_paddle_vl,
            "embed": EMBED_MODEL_ID,
            "reranker": os.environ.get("COLAB_RERANK_MODEL", RERANK_MODEL_ID),
            "table_engine": active_table_engine,
            "qa_llm_loaded": _STATE["qa_llm"] is not None,
            "vlm_loaded": _STATE["vlm"] is not None,
            "paddle_vl_loaded": _STATE["paddle_vl"] is not None,
            "embedder_loaded": _STATE["embedder"] is not None,
            "reranker_loaded": _STATE["reranker"] is not None,
            "doclayout_loaded": _STATE["doclayout"] is not None,
            "slanet_loaded": _STATE["slanet"] is not None,
            "vietocr_loaded": _STATE["vietocr"] is not None,
            "vietocr_error": _STATE["vietocr_error"],
        },
        "message": f"Colab GPU Worker sẵn sàng ({gpu.get('name', 'CPU')}).",
    }


def _normalize_synthesis_citations(answer: str, evidence_text: str) -> str:
    """Normalize comma-grouped citations and unambiguous [Trang P] refs to [i]."""
    page_to_indices: dict[int, list[int]] = {}
    for m in re.finditer(
        r"^\s*\[(\d+)\]\s*Trang\s+(\d+)\s*:",
        evidence_text,
        flags=re.MULTILINE | re.IGNORECASE,
    ):
        idx, page = int(m.group(1)), int(m.group(2))
        page_to_indices.setdefault(page, []).append(idx)

    normalized = re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda m: " ".join(f"[{part.strip()}]" for part in m.group(1).split(",")),
        answer,
    )

    def _replace_page_ref(match: re.Match[str]) -> str:
        page = int(match.group(1))
        indices = page_to_indices.get(page, [])
        return f"[{indices[0]}]" if len(indices) == 1 else match.group(0)

    normalized = re.sub(
        r"[\[(]?\s*(?:Trang|Page)\s+(\d+)\s*[\])]?",
        _replace_page_ref,
        normalized,
        flags=re.IGNORECASE,
    )
    if not re.search(r"\[\d+\]", normalized) and len(page_to_indices) == 1:
        only_idx = next(iter(page_to_indices.values()))
        if len(only_idx) == 1 and normalized.strip():
            normalized = f"{normalized.rstrip()} [{only_idx[0]}]"
    return normalized


@app.post("/v1/qa/synthesize", dependencies=[Depends(verify_auth)])
def synthesize(req: SynthesizeRequest) -> dict[str, Any]:
    started = time.perf_counter()
    messages = [
        {
            "role": "system",
            "content": (
                "Trả lời trực diện, ngắn gọn bằng tiếng Việt (1-3 dòng) chỉ dựa trên phần Bằng chứng. "
                "Bằng chứng có thể viết bằng tiếng Anh hoặc tiếng Việt; hãy đối chiếu đúng chỉ tiêu và "
                "BẮT BUỘC trích dẫn NGUYÊN VĂN chuỗi số và đơn vị từ bằng chứng gốc "
                "(KHÔNG tự làm tròn, KHÔNG quy đổi đơn vị hay viết tắt như đổi '13.217.639.635.987' thành '13,2 nghìn tỷ'). "
                "Mỗi ý một dòng và BẮT BUỘC gắn mã trích dẫn [1], [2]... đúng với số thứ tự trong ngoặc vuông của Bằng chứng ở cuối dòng. "
                "KHÔNG dùng [Trang 7] hay bỏ sót mã [1]; ví dụ đúng: "
                "'Tổng tài sản (Total Resources) là 522.213.704.761 VND [1].' "
                "Không tự tính toán số liệu mới. "
                "Với câu hỏi 'tại sao / nguyên nhân': chỉ được nêu nguyên nhân nếu đoạn [LOẠI: VĂN BẢN THUYẾT MINH] "
                "ghi rõ nguyên nhân và bắt buộc gắn mã trích dẫn [i] trỏ đúng đoạn đó ở mỗi dòng; "
                "nếu chỉ thấy số liệu tăng/giảm trên [LOẠI: BẢNG SỐ LIỆU] mà không có lời giải thích thì phải trả lời rõ là "
                "'chưa đủ bằng chứng giải thích nguyên nhân' kèm mã [1]."
            ),
        },
        {
            "role": "user",
            "content": f"Câu hỏi: {req.question}\nBằng chứng:\n{req.evidence}",
        },
    ]
    with _GPU_LOCK:
        answer, used_model = _run_qa_llm(messages, max_new_tokens=450)
    answer = _normalize_synthesis_citations(answer, req.evidence)
    return {
        "answer": answer,
        "model": used_model,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


@app.post("/v1/qa/parse_intent", dependencies=[Depends(verify_auth)])
def parse_intent(req: IntentRequest) -> dict[str, Any]:
    catalog_text = "\n".join(
        f"- {m['statement']}.{m['metric_code']}: {m['phrase']}" for m in req.metrics
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Trích xuất ý định câu hỏi tài chính thành JSON duy nhất với các khóa: "
                '{"statement": str|null, "metric_code": str|null, "periods": [str], '
                '"scope": "separate"|"consolidated"|null, "operation": "lookup"|"growth"|"difference"}. '
                "Chỉ chọn statement và metric_code từ danh sách bên dưới; nếu không khớp trả null."
            ),
        },
        {
            "role": "user",
            "content": f"Danh sách chỉ tiêu:\n{catalog_text}\n\nCâu hỏi: {req.question}",
        },
    ]
    with _GPU_LOCK:
        raw, _ = _run_qa_llm(messages, max_new_tokens=200)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}


@app.post("/v1/qa/plan_formula", dependencies=[Depends(verify_auth)])
def plan_formula(req: PlanFormulaRequest) -> dict[str, Any]:
    fact_lines = "\n".join(
        f"- {f.var}: metric={f.metric!r}, code={f.metric_code or '-'}, stmt={f.statement or '-'}, "
        f"period={f.period_label or '-'}, unit={f.unit or '-'}, scope={f.scope}, quality={f.quality}"
        for f in req.facts
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Bạn là bộ lập kế hoạch công thức tài chính an toàn (KHÔNG tự tính số). "
                "Dựa vào danh sách biến dữ kiện f0, f1... được cung cấp, hãy trả về JSON DUY NHẤT theo mẫu:\n"
                '{"supported": bool, "expression": str|null, "used_vars": [str], '
                '"result_unit": str, "label": str, "reason": str|null}.\n'
                "Quy tắc BẮT BUỘC:\n"
                "1) expression CHỈ được dùng tên biến trong danh sách (f0, f1...), hằng số thực/nguyên, "
                "toán tử +, -, *, /, ngoặc () và hàm avg(a, b) hoặc abs(x).\n"
                "2) KHÔNG trộn dữ kiện khác scope (separate vs consolidated) và KHÔNG chọn fact có quality='needs_review'.\n"
                "3) Nếu thiếu biến cần thiết hoặc câu hỏi mơ hồ, trả supported=false, expression=null và giải thích trong reason."
            ),
        },
        {
            "role": "user",
            "content": f"Danh sách dữ kiện ứng viên:\n{fact_lines}\n\nCâu hỏi: {req.question}",
        },
    ]
    with _GPU_LOCK:
        raw, _ = _run_qa_llm(messages, max_new_tokens=260)
    fallback = {
        "supported": False,
        "expression": None,
        "used_vars": [],
        "result_unit": "%",
        "label": "",
        "reason": "Không phân tích được công thức JSON hợp lệ từ mô hình.",
    }
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return fallback
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return fallback
    if not isinstance(parsed, dict):
        return fallback
    return {
        "supported": bool(parsed.get("supported", False)),
        "expression": parsed.get("expression") if isinstance(parsed.get("expression"), str) else None,
        "used_vars": [str(v) for v in (parsed.get("used_vars") or []) if isinstance(v, str)],
        "result_unit": str(parsed.get("result_unit") or "%"),
        "label": str(parsed.get("label") or ""),
        "reason": parsed.get("reason") if isinstance(parsed.get("reason"), str) else None,
    }


@app.post("/v1/chart/parse", dependencies=[Depends(verify_auth)])
def parse_chart(req: ImageRequest) -> dict[str, Any]:
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    prompt = (
        f"Đọc biểu đồ tài chính (tiêu đề tham khảo: {req.title or 'không rõ'}) và trả về JSON duy nhất: "
        '{"title": str, "chart_type": str, "unit": str|null, '
        '"series": [{"name": str, "points": [{"label": str, "value": float, "raw_value": str}]}]}. '
        "Không đoán số không nhìn thấy trên biểu đồ."
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    with _GPU_LOCK:
        raw = _run_vlm(messages, images=[image], max_new_tokens=600)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"title": req.title, "series": []}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"title": req.title, "series": []}


@app.post("/v1/table/verify_rows", dependencies=[Depends(verify_auth)])
def verify_table_rows(req: TableVerifyRowsRequest) -> dict[str, Any]:
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    rows_desc = "\n".join(
        f"- Mã {r.metric_code} ({r.metric}), kỳ {r.period_label or '?'}, giá trị OCR hiện tại: {r.current_raw_value or '?'}"
        for r in req.rows
    )
    prompt = (
        "Hãy đọc lại CHÍNH XÁC các con số trên ảnh bảng báo cáo tài chính cho các dòng dưới đây "
        "(giữ nguyên dấu chấm/phẩy/ngoặc âm như trên ảnh, KHÔNG tự tính toán hay bịa số). "
        "Chỉ trả về JSON duy nhất có dạng: "
        '{"items": [{"metric_code": str, "period_label": str|null, "raw_value": str|null, "value": float|null, "confidence_note": str|null}]}.\n'
        f"Báo cáo: {req.statement or 'không rõ'}\n"
        f"Danh sách dòng cần đối chiếu:\n{rows_desc}"
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    with _GPU_LOCK:
        raw = _run_vlm(messages, images=[image], max_new_tokens=600)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"items": []}
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"items": []}


@app.post("/v1/embed", dependencies=[Depends(verify_auth)])
def embed(req: EmbedRequest) -> dict[str, Any]:
    with _GPU_LOCK:
        try:
            model = _get_embedder()
            vectors = model.encode(req.texts, normalize_embeddings=True).tolist()
        finally:
            _release_cuda_cache()
    return {"embeddings": vectors, "model": EMBED_MODEL_ID}


@app.post("/v1/rerank", dependencies=[Depends(verify_auth)])
def rerank(req: RerankRequest) -> dict[str, Any]:
    active_model = os.environ.get("COLAB_RERANK_MODEL", RERANK_MODEL_ID)
    if not req.passages:
        return {"scores": [], "ranked_indices": [], "model": active_model}
    with _GPU_LOCK:
        try:
            model = _get_reranker()
            pairs = [(req.query, passage[:1500]) for passage in req.passages]

            def _predict(batch_size: int):
                try:
                    return model.predict(pairs, batch_size=batch_size)
                except TypeError:
                    return model.predict(pairs)

            try:
                raw_scores = _predict(16)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                logging.getLogger(__name__).warning(
                    "Colab reranker CUDA OOM; evicting idle models and retrying with batch_size=4"
                )
                _release_cuda_cache()
                _ensure_vram_budget(min_free_gb=999.0, keep={"reranker"})
                raw_scores = _predict(4)
            raw_list = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)
            scores = [float(s) for s in raw_list]
            if len(scores) != len(req.passages):
                raise RuntimeError("Reranker returned mismatched score count")
            ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            if req.top_n is not None and req.top_n >= 0:
                ranked = ranked[: req.top_n]
        except Exception as exc:
            logging.getLogger(__name__).exception("Colab rerank failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            _release_cuda_cache()
    return {"scores": scores, "ranked_indices": ranked, "model": active_model}


@app.post("/v1/ocr", dependencies=[Depends(verify_auth)])
def remote_ocr(req: ImageRequest) -> dict[str, Any]:
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    with _GPU_LOCK:
        try:
            lines = _run_rapidocr_lines(image)
        except Exception as exc:
            logging.getLogger(__name__).exception("Remote OCR failed")
            _release_cuda_cache()
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    return {"lines": lines, "warnings": []}


def _overlap_ratio(inner: list[float], outer: list[float]) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if area <= 0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / area


def _dedupe_boxes(
    boxes: list[list[float]],
    *,
    iou_threshold: float = 0.70,
    containment_threshold: float = 0.85,
) -> list[list[float]]:
    valid: list[tuple[float, list[float]]] = []
    for box in boxes:
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area <= 0.0:
            continue
        valid.append((area, [x0, y0, x1, y1]))
    valid.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, list[float]]] = []
    for area, box in valid:
        duplicate = False
        for k_area, k_box in kept:
            ix0 = max(box[0], k_box[0])
            iy0 = max(box[1], k_box[1])
            ix1 = min(box[2], k_box[2])
            iy1 = min(box[3], k_box[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            union = area + k_area - inter
            iou = inter / union if union > 0.0 else 0.0
            containment = inter / min(area, k_area)
            if iou >= iou_threshold or containment >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append((area, box))
    return [box for _, box in kept]


_NON_TABLE_SPECIAL_TOKENS_RE = re.compile(
    r"<\|(?:im_start|im_end|endoftext|end|assistant|user|system)\|>"
    r"|<｜[^｜]+｜>"
    r"|</?(?:s|pad|eos|bos)>",
    re.IGNORECASE,
)


def _get_table_parser_funcs():
    src_dir = Path(__file__).resolve().parents[1] / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from financial_rag.table_parsers import align_cells_to_lines, parse_table_markup

    return parse_table_markup, align_cells_to_lines


def _resize_for_paddle_vl(image):
    max_pixels = int(os.environ.get("COLAB_PADDLE_VL_MAX_PIXELS", PADDLE_VL_MAX_PIXELS))
    max_side = int(os.environ.get("COLAB_PADDLE_VL_MAX_SIDE", PADDLE_VL_MAX_SIDE))
    w = int(getattr(image, "width", 0) or 0)
    h = int(getattr(image, "height", 0) or 0)
    if w <= 0 or h <= 0 or not hasattr(image, "resize"):
        return image
    scale = 1.0
    if max(w, h) > max_side:
        scale = min(scale, max_side / max(w, h))
    if (w * scale) * (h * scale) > max_pixels:
        scale = min(scale, (max_pixels / (w * h)) ** 0.5)
    if scale >= 0.999:
        return image
    nw = max(16, round(w * scale))
    nh = max(16, round(h * scale))
    try:
        from PIL import Image

        return image.resize((nw, nh), Image.Resampling.LANCZOS)
    except (ImportError, AttributeError, TypeError):
        return image.resize((nw, nh))


def _clean_paddle_vl_output(raw: str) -> str:
    return _NON_TABLE_SPECIAL_TOKENS_RE.sub("", raw or "").strip()


def _run_paddle_vl_table(image, *, max_time: float | None = None) -> str:
    import torch

    _ensure_vram_budget(min_free_gb=5.0, keep={"paddle_vl", "doclayout", "vietocr"})
    resized = _resize_for_paddle_vl(image)
    model, processor = _get_paddle_vl()
    max_new_tokens = max(
        256, int(os.environ.get("COLAB_PADDLE_VL_MAX_TOKENS", str(PADDLE_VL_MAX_TOKENS)))
    )
    effective_max_time = (
        max_time
        if max_time is not None
        else max(
            0.0,
            float(os.environ.get("COLAB_PADDLE_VL_TABLE_TIMEOUT", str(PADDLE_VL_TABLE_TIMEOUT))),
        )
    )
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if effective_max_time > 0:
        gen_kwargs["max_time"] = effective_max_time
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Table Recognition:"},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    raw_inputs = processor(text=[prompt_text], images=[resized], padding=True, return_tensors="pt")
    model_device = getattr(model, "device", "cpu")
    model_dtype = getattr(model, "dtype", None)
    if hasattr(raw_inputs, "items"):
        moved_inputs: Any = {}
        for key, val in raw_inputs.items():
            if hasattr(val, "to"):
                if (
                    model_dtype is not None
                    and hasattr(val, "is_floating_point")
                    and val.is_floating_point()
                ):
                    moved_inputs[key] = val.to(device=model_device, dtype=model_dtype)
                else:
                    moved_inputs[key] = val.to(model_device)
            else:
                moved_inputs[key] = val
    elif hasattr(raw_inputs, "to"):
        moved_inputs = raw_inputs.to(model_device)
    else:
        moved_inputs = raw_inputs

    def _generate_table(inputs):
        try:
            with torch.inference_mode():
                return model.generate(**inputs, **gen_kwargs)
        except TypeError as exc:
            if "max_time" not in str(exc) or "max_time" not in gen_kwargs:
                raise
            fallback_kwargs = {k: v for k, v in gen_kwargs.items() if k != "max_time"}
            with torch.inference_mode():
                return model.generate(**inputs, **fallback_kwargs)

    try:
        started = time.monotonic()
        try:
            generated = _generate_table(moved_inputs)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            _release_cuda_cache()
            _ensure_vram_budget(min_free_gb=999.0, keep={"paddle_vl"})
            started = time.monotonic()
            generated = _generate_table(moved_inputs)
        elapsed = time.monotonic() - started
        prompt_len = moved_inputs["input_ids"].shape[1]
        trimmed = generated[0][prompt_len:]
        try:
            decoded = processor.decode(trimmed, skip_special_tokens=False)
        except TypeError:
            decoded = processor.decode(trimmed)
        cleaned = _clean_paddle_vl_output(decoded)
        lowered = cleaned.lower()
        if (
            effective_max_time > 0
            and elapsed >= effective_max_time * 0.98
            and "</otsl>" not in lowered
            and "</table>" not in lowered
        ):
            raise TimeoutError(f"vượt giới hạn {effective_max_time:.0f}s/bảng")
        return cleaned
    finally:
        del raw_inputs, moved_inputs
        _release_cuda_cache()


def _extract_paddle_vl_table_colab(
    image,
    tbox: list[float],
    lines: list[dict[str, Any]],
    *,
    max_time: float | None = None,
) -> dict[str, Any] | None:
    tx0 = max(0, int(tbox[0]) - 4)
    ty0 = max(0, int(tbox[1]) - 4)
    tx1 = min(image.width, int(tbox[2]) + 4)
    ty1 = min(image.height, int(tbox[3]) + 4)
    if tx1 - tx0 < 20 or ty1 - ty0 < 20:
        return None
    crop = image.crop((tx0, ty0, tx1, ty1))
    markup = (
        _run_paddle_vl_table(crop, max_time=max_time)
        if max_time is not None
        else _run_paddle_vl_table(crop)
    )
    parse_table_markup, align_cells_to_lines = _get_table_parser_funcs()
    cells = parse_table_markup(markup)
    if not cells:
        return None
    inside = [ln for ln in lines if _overlap_ratio(ln["bbox"], tbox) >= 0.5]
    aligned = align_cells_to_lines(cells, inside, table_bbox=tbox)
    return {
        "bbox": tbox,
        "cells": aligned,
        "engine": "paddleocr_vl_1.8",
        "region_source": "doclayout_yolo",
        "warnings": [],
    }


def _extract_slanet_table_colab(
    image,
    tbox: list[float],
    lines: list[dict[str, Any]],
    *,
    predictor=None,
) -> dict[str, Any] | None:
    import numpy as np

    tx0 = max(0, int(tbox[0]))
    ty0 = max(0, int(tbox[1]))
    tx1 = min(image.width, int(tbox[2]))
    ty1 = min(image.height, int(tbox[3]))
    if tx1 - tx0 < 20 or ty1 - ty0 < 20:
        return None
    slanet = _get_slanet()
    crop = image.crop((tx0, ty0, tx1, ty1))
    pred = slanet(np.asarray(crop)[:, :, ::-1].copy())
    raw_cells = getattr(pred, "cell_bboxes", None)
    raw_logic = getattr(pred, "logic_points", None)
    if not raw_cells or not raw_logic:
        return None
    cell_boxes = raw_cells[0]
    logic_pts = raw_logic[0]
    if len(cell_boxes) != len(logic_pts) or not len(cell_boxes):
        return None
    cells: list[dict[str, Any]] = []
    for cb, lp in zip(cell_boxes, logic_pts, strict=False):
        r0, r1, c0, c1 = map(int, lp)
        if r1 < r0 or c1 < c0:
            continue
        cbox = _box_xyxy(cb)
        cells.append(
            {
                "row": r0,
                "col": c0,
                "row_span": r1 - r0 + 1,
                "col_span": c1 - c0 + 1,
                "bbox": [
                    float(cbox[0] + tx0),
                    float(cbox[1] + ty0),
                    float(cbox[2] + tx0),
                    float(cbox[3] + ty0),
                ],
                "text": "",
                "confidence": None,
            }
        )
    inside = [ln for ln in lines if _overlap_ratio(ln["bbox"], tbox) >= 0.6]
    assigned: list[list[dict[str, Any]]] = [[] for _ in cells]
    ambiguous_lines: list[dict[str, Any]] = []
    for ln in inside:
        matches = sorted(
            ((_overlap_ratio(ln["bbox"], c["bbox"]), i) for i, c in enumerate(cells)),
            reverse=True,
        )
        covered = sum(score for score, _ in matches if score >= 0.10)
        if not matches or covered < 0.60:
            continue
        if len(matches) > 1 and matches[1][0] >= 0.20:
            ambiguous_lines.append(ln)
            continue
        if matches[0][0] < 0.60:
            continue
        assigned[matches[0][1]].append(ln)
    for c_obj, parts in zip(cells, assigned, strict=True):
        parts.sort(key=lambda item: (round(item["bbox"][1] / 3), item["bbox"][0]))
        c_obj["text"] = " ".join(p["text"] for p in parts)
        confs = [p["confidence"] for p in parts if p["confidence"] is not None]
        c_obj["confidence"] = min(confs) if len(confs) == len(parts) and confs else None

    table_warnings: list[str] = []
    if ambiguous_lines and predictor is not None:
        ambiguous_indices: list[int] = []
        for idx, c_obj in enumerate(cells):
            if c_obj["text"].strip():
                continue
            cb = c_obj["bbox"]
            c_area = max((cb[2] - cb[0]) * (cb[3] - cb[1]), 1e-6)
            for ln in ambiguous_lines:
                lb = ln["bbox"]
                ix0, iy0 = max(cb[0], lb[0]), max(cb[1], lb[1])
                ix1, iy1 = min(cb[2], lb[2]), min(cb[3], lb[3])
                if ix1 - ix0 < 2 or iy1 - iy0 < 2:
                    continue
                inter_area = (ix1 - ix0) * (iy1 - iy0)
                if _overlap_ratio(lb, cb) >= 0.05 or inter_area / c_area >= 0.05:
                    ambiguous_indices.append(idx)
                    break
        if ambiguous_indices:
            cell_crops: list[Any] = []
            crop_indices: list[int] = []
            for idx in ambiguous_indices:
                cb = cells[idx]["bbox"]
                cx0 = max(0, int(cb[0]) - 2)
                cy0 = max(0, int(cb[1]) - 2)
                cx1 = min(image.width, int(cb[2]) + 2)
                cy1 = min(image.height, int(cb[3]) + 2)
                if cx1 - cx0 >= 2 and cy1 - cy0 >= 2:
                    cell_crops.append(image.crop((cx0, cy0, cx1, cy1)))
                    crop_indices.append(idx)
            if cell_crops:
                try:
                    preds = _predict_vietocr_batch(predictor, cell_crops)
                    recovered = 0
                    for idx, txt in zip(crop_indices, preds, strict=True):
                        if txt.strip():
                            cells[idx]["text"] = txt.strip()
                            recovered += 1
                    if recovered > 0:
                        table_warnings.append(
                            f"Đã khôi phục {recovered} ô trống giao nhiều cột bằng cell-level VietOCR trên Colab."
                        )
                except (RuntimeError, ValueError, TypeError, OSError) as exc:
                    table_warnings.append(f"Cell-level VietOCR thất bại trên Colab: {exc}")

    return {
        "bbox": tbox,
        "cells": cells,
        "engine": "slanet_plus",
        "region_source": "doclayout_yolo",
        "warnings": table_warnings,
    }


@app.post("/v1/page/parse", dependencies=[Depends(verify_auth)])
def parse_page(req: ImageRequest) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    warnings: list[str] = []
    table_boxes: list[list[float]] = []
    chart_boxes: list[list[float]] = []

    with _GPU_LOCK:
        page_started = time.monotonic()
        try:
            try:
                doclayout = _get_doclayout()
                device = "cuda:0" if _gpu_info().get("available") else "cpu"
                det_res = doclayout.predict(
                    np.asarray(image)[:, :, ::-1],
                    imgsz=1024,
                    conf=0.25,
                    device=device,
                    verbose=False,
                )[0]
                names = getattr(det_res, "names", {}) or {}
                if det_res.boxes is not None and len(det_res.boxes) > 0:
                    xyxy = det_res.boxes.xyxy.cpu().numpy()
                    clss = det_res.boxes.cls.cpu().numpy().astype(int)
                    for box, cls_id in zip(xyxy, clss, strict=False):
                        label = str(names.get(int(cls_id), "")).lower()
                        coords = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                        if label == "table" or int(cls_id) == 5:
                            table_boxes.append(coords)
                        elif label == "figure" or int(cls_id) == 3:
                            chart_boxes.append(coords)
                table_boxes = _dedupe_boxes(table_boxes)
                chart_boxes = _dedupe_boxes(chart_boxes)
            except (ImportError, RuntimeError, ValueError, OSError, AttributeError, IndexError, TypeError) as exc:
                warnings.append(f"DocLayout-YOLO chưa khả dụng: {exc}")

            lines: list[dict[str, Any]] = []
            used_vietocr = False
            predictor = None
            try:
                predictor = _get_vietocr()
            except (ImportError, RuntimeError, ValueError, OSError, AttributeError, TypeError) as exc:
                warnings.append(f"VietOCR GPU fallback sang RapidOCR: {exc}")

            det_boxes = _run_rapidocr_det_boxes(image) if predictor is not None else None
            if predictor is not None and det_boxes:
                crops: list[Any] = []
                crop_indices: list[int] = []
                for idx, xyxy in enumerate(det_boxes):
                    lines.append({"text": "", "bbox": xyxy, "confidence": None})
                    x0, y0, x1, y1 = xyxy
                    if x1 - x0 < 4 or y1 - y0 < 4:
                        continue
                    cx0 = max(0, int(x0) - 2)
                    cy0 = max(0, int(y0) - 2)
                    cx1 = min(image.width, int(x1) + 2)
                    cy1 = min(image.height, int(y1) + 2)
                    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
                        continue
                    crops.append(image.crop((cx0, cy0, cx1, cy1)))
                    crop_indices.append(idx)
                try:
                    preds = _predict_vietocr_batch(predictor, crops)
                    for idx, pred in zip(crop_indices, preds, strict=True):
                        if pred:
                            lines[idx]["text"] = pred
                    lines = [item for item in lines if item["text"]]
                    used_vietocr = True
                except (ImportError, RuntimeError, ValueError, OSError, AttributeError, TypeError) as exc:
                    warnings.append(f"VietOCR GPU fallback sang RapidOCR: {exc}")
                    lines = []

            if not used_vietocr:
                raw_lines = _run_rapidocr_lines(image)
                for item in raw_lines:
                    lines.append(
                        {
                            "text": item["text"],
                            "bbox": _box_xyxy(item["bbox"]),
                            "confidence": item.get("confidence"),
                        }
                    )
                if predictor is not None and lines:
                    crops = []
                    crop_indices = []
                    for idx, item in enumerate(lines):
                        x0, y0, x1, y1 = item["bbox"]
                        if x1 - x0 < 4 or y1 - y0 < 4:
                            continue
                        cx0 = max(0, int(x0) - 2)
                        cy0 = max(0, int(y0) - 2)
                        cx1 = min(image.width, int(x1) + 2)
                        cy1 = min(image.height, int(y1) + 2)
                        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
                            continue
                        crops.append(image.crop((cx0, cy0, cx1, cy1)))
                        crop_indices.append(idx)
                    try:
                        preds = _predict_vietocr_batch(predictor, crops)
                        for idx, pred in zip(crop_indices, preds, strict=True):
                            if pred:
                                lines[idx]["text"] = pred
                        used_vietocr = True
                    except (ImportError, RuntimeError, ValueError, OSError, AttributeError, TypeError) as exc:
                        warnings.append(f"VietOCR GPU fallback sang RapidOCR: {exc}")

            structured_tables: list[dict[str, Any]] = []
            if table_boxes:
                active_table_engine = (
                    os.environ.get("COLAB_TABLE_ENGINE", TABLE_ENGINE).strip().lower() or TABLE_ENGINE
                )
                page_budget = max(
                    15.0,
                    float(os.environ.get("COLAB_PADDLE_VL_PAGE_BUDGET", str(PADDLE_VL_PAGE_BUDGET))),
                )
                table_timeout = max(
                    10.0,
                    float(
                        os.environ.get("COLAB_PADDLE_VL_TABLE_TIMEOUT", str(PADDLE_VL_TABLE_TIMEOUT))
                    ),
                )
                for tbox in table_boxes[:20]:
                    extracted_table: dict[str, Any] | None = None
                    if active_table_engine == "paddleocr_vl":
                        remaining = page_budget - (time.monotonic() - page_started)
                        if remaining < 8.0:
                            warnings.append(
                                "Hết ngân sách thời gian trang cho PaddleOCR-VL-1.8; "
                                "fallback sang SLANet_plus để tránh timeout tunnel."
                            )
                        else:
                            try:
                                extracted_table = _extract_paddle_vl_table_colab(
                                    image,
                                    tbox,
                                    lines,
                                    max_time=min(table_timeout, remaining),
                                )
                                if extracted_table is None:
                                    warnings.append(
                                        "PaddleOCR-VL-1.8 không tách được ô từ vùng bảng; fallback sang SLANet_plus."
                                    )
                            except (
                                ImportError,
                                RuntimeError,
                                ValueError,
                                OSError,
                                AttributeError,
                                IndexError,
                                TypeError,
                            ) as exc:
                                warnings.append(
                                    f"PaddleOCR-VL-1.8 thất bại trên Colab ({exc}); fallback sang SLANet_plus."
                                )
                    if extracted_table is None:
                        try:
                            extracted_table = _extract_slanet_table_colab(
                                image, tbox, lines, predictor=predictor
                            )
                        except (
                            ImportError,
                            RuntimeError,
                            ValueError,
                            OSError,
                            AttributeError,
                            IndexError,
                            TypeError,
                        ) as exc:
                            warnings.append(f"SLANet_plus thất bại trên Colab: {exc}")
                    if extracted_table is not None:
                        warnings.extend(extracted_table.get("warnings") or [])
                        structured_tables.append(extracted_table)
        except Exception as exc:
            logging.getLogger(__name__).exception("Colab parse_page failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            _release_cuda_cache()

    return {
        "width": image.width,
        "height": image.height,
        "lines": lines,
        "tables": table_boxes,
        "charts": chart_boxes,
        "structured_tables": structured_tables,
        "ocr_engine": "vietocr+rapidocr" if used_vietocr else "rapidocr",
        "warnings": warnings,
    }
