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
EMBED_MODEL_ID = os.environ.get("COLAB_EMBED_MODEL", "BAAI/bge-m3")
USE_4BIT = os.environ.get("COLAB_4BIT", "true").lower() in {"1", "true", "yes"}

_STATE: dict[str, Any] = {
    "vlm": None,
    "processor": None,
    "embedder": None,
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


class ImageRequest(BaseModel):
    image_base64: str
    dpi: int = 200
    title: str = ""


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


def _get_vlm():
    if _STATE["vlm"] is not None:
        return _STATE["vlm"], _STATE["processor"]
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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


def _get_embedder():
    if _STATE["embedder"] is not None:
        return _STATE["embedder"]
    from sentence_transformers import SentenceTransformer

    device = "cuda" if _gpu_info().get("available") else "cpu"
    model = SentenceTransformer(EMBED_MODEL_ID, device=device)
    _STATE["embedder"] = model
    return model


def _release_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _run_vlm(messages: list[dict[str, Any]], *, images=None, max_new_tokens: int = 512) -> str:
    import torch

    model, processor = _get_vlm()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    proc_kwargs: dict[str, Any] = {"text": [text], "padding": True, "return_tensors": "pt"}
    if images is not None:
        proc_kwargs["images"] = images
    inputs = processor(**proc_kwargs).to(model.device)
    try:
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

    bgr = np.asarray(image)[:, :, ::-1]
    ocr = _get_rapidocr()
    try:
        result = ocr(bgr, use_det=True, use_cls=False, use_rec=False)
    except TypeError:
        return None
    except (RuntimeError, OSError, ValueError, AttributeError) as exc:
        logging.getLogger(__name__).warning("RapidOCR det fallback to CPU (%s)", exc)
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        try:
            result = ocr(bgr, use_det=True, use_cls=False, use_rec=False)
        except TypeError:
            return None
    raw_boxes = None
    if isinstance(result, tuple):
        raw_boxes = result[0]
    else:
        raw_boxes = getattr(result, "boxes", None)
    if raw_boxes is None:
        return []
    return [_box_xyxy(box) for box in raw_boxes]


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

    bgr = np.asarray(image)[:, :, ::-1]
    ocr = _get_rapidocr()
    try:
        result = ocr(bgr)
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as exc:
        logging.getLogger(__name__).warning("RapidOCR lines fallback to CPU (%s)", exc)
        _STATE["ocr"] = None
        ocr = _get_rapidocr(force_cpu=True)
        result = ocr(bgr)
    lines: list[dict[str, Any]] = []
    if isinstance(result, tuple):
        raw_items = result[0] if result[0] is not None else []
        for item in raw_items:
            if len(item) >= 3:
                lines.append(
                    {
                        "text": str(item[1]),
                        "bbox": np.asarray(item[0], dtype=float).tolist(),
                        "confidence": float(item[2]) if item[2] is not None else None,
                    }
                )
        return lines
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    for box, txt, score in zip(
        [] if boxes is None else list(boxes),
        [] if txts is None else list(txts),
        [] if scores is None else list(scores),
        strict=False,
    ):
        lines.append(
            {
                "text": str(txt),
                "bbox": np.asarray(box, dtype=float).tolist(),
                "confidence": float(score) if score is not None else None,
            }
        )
    return lines


@app.get("/health", dependencies=[Depends(verify_auth)])
def health() -> dict[str, Any]:
    gpu = _gpu_info()
    return {
        "status": "ok",
        "gpu": gpu,
        "models": {
            "vlm": VLM_MODEL_ID,
            "embed": EMBED_MODEL_ID,
            "vlm_loaded": _STATE["vlm"] is not None,
            "embedder_loaded": _STATE["embedder"] is not None,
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
        r"[\[(]\s*Trang\s+(\d+)\s*[\])]",
        _replace_page_ref,
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


@app.post("/v1/qa/synthesize", dependencies=[Depends(verify_auth)])
def synthesize(req: SynthesizeRequest) -> dict[str, Any]:
    started = time.perf_counter()
    messages = [
        {
            "role": "system",
            "content": (
                "Trả lời ngắn gọn bằng tiếng Việt chỉ dựa trên phần Bằng chứng. "
                "Mỗi ý một dòng và BẮT BUỘC gắn mã trích dẫn [1], [2]... đúng với số thứ tự trong ngoặc vuông của Bằng chứng. "
                "KHÔNG dùng [Trang 7] hay bỏ sót mã [1]; ví dụ đúng: "
                "'Tài sản ngắn hạn cuối kỳ là 360.335.573.840 VND [1].' "
                "Không tự tính toán hoặc làm tròn số; giữ nguyên số và đơn vị gốc. "
                "Nếu nguồn không giải thích nguyên nhân thì phải nói rõ chưa đủ bằng chứng kèm mã [1]."
            ),
        },
        {
            "role": "user",
            "content": f"Câu hỏi: {req.question}\nBằng chứng:\n{req.evidence}",
        },
    ]
    with _GPU_LOCK:
        answer = _run_vlm(messages, max_new_tokens=450)
    answer = _normalize_synthesis_citations(answer, req.evidence)
    return {
        "answer": answer,
        "model": VLM_MODEL_ID,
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
        raw = _run_vlm(messages, max_new_tokens=200)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {"statement": None, "metric_code": None, "periods": [], "operation": "lookup"}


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


@app.post("/v1/embed", dependencies=[Depends(verify_auth)])
def embed(req: EmbedRequest) -> dict[str, Any]:
    with _GPU_LOCK:
        try:
            model = _get_embedder()
            vectors = model.encode(req.texts, normalize_embeddings=True).tolist()
        finally:
            _release_cuda_cache()
    return {"embeddings": vectors, "model": EMBED_MODEL_ID}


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


@app.post("/v1/page/parse", dependencies=[Depends(verify_auth)])
def parse_page(req: ImageRequest) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    warnings: list[str] = []
    table_boxes: list[list[float]] = []
    chart_boxes: list[list[float]] = []

    with _GPU_LOCK:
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
            if predictor is not None and det_boxes is not None:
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
                try:
                    slanet = _get_slanet()
                    for tbox in table_boxes[:20]:
                        tx0 = max(0, int(tbox[0]))
                        ty0 = max(0, int(tbox[1]))
                        tx1 = min(image.width, int(tbox[2]))
                        ty1 = min(image.height, int(tbox[3]))
                        if tx1 - tx0 < 20 or ty1 - ty0 < 20:
                            continue
                        crop = image.crop((tx0, ty0, tx1, ty1))
                        pred = slanet(np.asarray(crop)[:, :, ::-1].copy())
                        raw_cells = getattr(pred, "cell_bboxes", None)
                        raw_logic = getattr(pred, "logic_points", None)
                        if not raw_cells or not raw_logic:
                            continue
                        cell_boxes = raw_cells[0]
                        logic_pts = raw_logic[0]
                        if len(cell_boxes) != len(logic_pts) or not len(cell_boxes):
                            continue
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
                        for ln in inside:
                            matches = sorted(
                                ((_overlap_ratio(ln["bbox"], c["bbox"]), i) for i, c in enumerate(cells)),
                                reverse=True,
                            )
                            if not matches or matches[0][0] < 0.60:
                                continue
                            if len(matches) > 1 and matches[1][0] >= 0.20:
                                continue
                            assigned[matches[0][1]].append(ln)
                        for c_obj, parts in zip(cells, assigned, strict=True):
                            parts.sort(key=lambda item: (round(item["bbox"][1] / 3), item["bbox"][0]))
                            c_obj["text"] = " ".join(p["text"] for p in parts)
                            confs = [p["confidence"] for p in parts if p["confidence"] is not None]
                            c_obj["confidence"] = min(confs) if len(confs) == len(parts) and confs else None
                        structured_tables.append(
                            {
                                "bbox": tbox,
                                "cells": cells,
                                "engine": "slanet_plus",
                                "region_source": "doclayout_yolo",
                                "warnings": [],
                            }
                        )
                except (ImportError, RuntimeError, ValueError, OSError, AttributeError, IndexError, TypeError) as exc:
                    warnings.append(f"SLANet_plus thất bại trên Colab: {exc}")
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
