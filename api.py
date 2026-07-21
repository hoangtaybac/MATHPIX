import os

# Railway chạy CPU. Phải đặt các cờ này TRƯỚC khi import Paddle/PaddleOCR
# để tránh lỗi oneDNN/PIR: ConvertPirAttribute2RuntimeAttribute not support.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")
os.environ.setdefault("FLAGS_use_onednn", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import re, tempfile, base64, shutil, subprocess, uuid, html as html_lib, zipfile, threading
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PyPDF2 import PdfReader

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from PIL import Image
except Exception:
    Image = None

app = FastAPI(title="Hoang Tay Bac Local Math OCR", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class ExportDocxPayload(BaseModel):
    content: str = ""
    images: Dict[str, str] = {}
    title: Optional[str] = "ket-qua-ocr"

class ExportPreviewHtmlPayload(BaseModel):
    html: str = ""
    title: Optional[str] = "ket-qua-ocr"

_ENGINE_LOCK = threading.Lock()
_PADDLE_ENGINE = None
_FORMULA_ENGINE = None
_ENGINE_ERRORS: Dict[str, str] = {}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_paddle_engine():
    global _PADDLE_ENGINE
    if _PADDLE_ENGINE is not None:
        return _PADDLE_ENGINE
    with _ENGINE_LOCK:
        if _PADDLE_ENGINE is not None:
            return _PADDLE_ENGINE
        try:
            from paddleocr import PaddleOCR

            use_gpu = _env_bool("USE_GPU", False)
            lang = os.getenv("PADDLE_LANG", "vi")

            # Cấu hình ưu tiên PaddleOCR 3.x trên CPU Railway.
            # enable_mkldnn=False là phần quan trọng để tránh lỗi oneDNN/PIR.
            attempts = [
                {
                    "lang": lang,
                    "device": "gpu:0" if use_gpu else "cpu",
                    "enable_mkldnn": False,
                    "cpu_threads": int(os.getenv("OCR_CPU_THREADS", "1")),
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                },
                {
                    "lang": lang,
                    "device": "gpu:0" if use_gpu else "cpu",
                    "enable_mkldnn": False,
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                },
                # Tương thích PaddleOCR 2.x nếu người dùng tự hạ phiên bản.
                {
                    "lang": lang,
                    "use_angle_cls": False,
                    "show_log": False,
                    "use_gpu": use_gpu,
                    "enable_mkldnn": False,
                },
            ]
            errors = []
            for kwargs in attempts:
                try:
                    _PADDLE_ENGINE = PaddleOCR(**kwargs)
                    _ENGINE_ERRORS.pop("paddleocr", None)
                    return _PADDLE_ENGINE
                except (TypeError, ValueError) as exc:
                    errors.append(str(exc))

            raise RuntimeError(" | ".join(errors[-3:]) or "Không thể khởi tạo PaddleOCR")
        except Exception as exc:
            _ENGINE_ERRORS["paddleocr"] = str(exc)
            raise RuntimeError(
                "Không khởi tạo được PaddleOCR nội bộ. "
                "Đã tắt oneDNN/MKLDNN/PIR nhưng engine vẫn lỗi. "
                f"Chi tiết: {exc}"
            )


def _get_formula_engine(required: bool = False):
    global _FORMULA_ENGINE
    if _FORMULA_ENGINE is not None:
        return _FORMULA_ENGINE
    if _env_bool("DISABLE_FORMULA_OCR", False):
        if required:
            raise RuntimeError("Formula OCR đang bị tắt bởi DISABLE_FORMULA_OCR")
        return None
    with _ENGINE_LOCK:
        if _FORMULA_ENGINE is not None:
            return _FORMULA_ENGINE
        try:
            from pix2tex.cli import LatexOCR
            _FORMULA_ENGINE = LatexOCR()
            return _FORMULA_ENGINE
        except Exception as exc:
            _ENGINE_ERRORS["pix2tex"] = str(exc)
            if required:
                raise RuntimeError(f"Không khởi tạo được mô hình công thức pix2tex: {exc}")
            return None


def _paddle_result_to_lines(raw) -> List[Dict[str, Any]]:
    """Chuẩn hóa kết quả PaddleOCR 2.x/3.x thành bbox, text và confidence."""
    lines: List[Dict[str, Any]] = []
    if raw is None:
        return lines

    def add_line(box, text, confidence=0.0):
        try:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            text = str(text or "").strip()
            if text:
                lines.append({"bbox": bbox, "text": text, "confidence": float(confidence or 0.0)})
        except Exception:
            pass

    # PaddleOCR 3.x: predict() trả Result/dict có rec_texts, rec_scores, rec_polys.
    results = raw if isinstance(raw, list) else [raw]
    for result in results:
        data = result
        if not isinstance(data, dict):
            for attr in ("json", "res"):
                try:
                    value = getattr(result, attr)
                    data = value() if callable(value) else value
                    if isinstance(data, dict):
                        break
                except Exception:
                    pass
        if isinstance(data, dict):
            if isinstance(data.get("res"), dict):
                data = data["res"]
            texts = data.get("rec_texts") or data.get("texts") or []
            scores = data.get("rec_scores") or data.get("scores") or []
            polys = data.get("rec_polys") or data.get("dt_polys") or data.get("polys") or []
            if texts and polys:
                for i, text in enumerate(texts):
                    add_line(polys[i], text, scores[i] if i < len(scores) else 0.0)
                continue

    if lines:
        lines.sort(key=lambda x: (round(x["bbox"][1] / 12), x["bbox"][0]))
        return lines

    # PaddleOCR 2.x: ocr() thường trả [[[box, (text, score)], ...]].
    pages = raw if isinstance(raw, list) else [raw]
    if len(pages) == 1 and isinstance(pages[0], list):
        pages = pages[0]
    for item in pages:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box, rec = item[0], item[1]
        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
            add_line(box, rec[0], rec[1])
        else:
            add_line(box, rec, 0.0)
    lines.sort(key=lambda x: (round(x["bbox"][1] / 12), x["bbox"][0]))
    return lines


def _crop_with_padding(image, bbox, padding: int = 5):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
    x2, y2 = min(image.width, x2 + padding), min(image.height, y2 + padding)
    return image.crop((x1, y1, x2, y2))


def _looks_like_formula(text: str, crop=None) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    math_marks = len(re.findall(r"[=+×÷√∫∑∏∞≤≥≠±∓<>^_{}\\]|\d\s*/\s*\d", text))
    letters = len(re.findall(r"[A-Za-zÀ-ỹ]", text))
    digits = len(re.findall(r"\d", text))
    words = re.findall(r"[A-Za-zÀ-ỹ]{3,}", text)
    common_vietnamese = sum(w.lower() in {
        "cho", "với", "tìm", "rút", "gọn", "biểu", "thức", "tính", "giá", "trị",
        "trong", "đó", "thực", "hiện", "phép", "chứng", "minh", "điều", "kiện"
    } for w in words)
    if common_vietnamese >= 1 and math_marks < 3:
        return False
    if math_marks >= 2:
        return True
    if digits >= 2 and letters <= 5 and any(ch in text for ch in "/()[]"):
        return True
    # Căn/phân số thường khiến OCR chữ có confidence thấp và ít từ tự nhiên.
    if crop is not None and letters <= 10 and len(words) <= 2:
        try:
            import numpy as np
            arr = np.asarray(crop.convert("L"))
            dark = arr < 100
            row_density = dark.mean(axis=1) if dark.size else []
            if len(row_density) and float(max(row_density)) > 0.55:
                return True
        except Exception:
            pass
    return False


def _clean_latex_from_model(value: str) -> str:
    value = (value or "").strip()
    value = re.sub(r"^\$+|\$+$", "", value).strip()
    value = value.replace("\\left .", "").replace("\\right .", "")
    value = re.sub(r"\s+", " ", value)
    return value


def _recognize_formula(crop) -> Optional[str]:
    engine = _get_formula_engine(required=False)
    if engine is None:
        return None
    try:
        latex = _clean_latex_from_model(str(engine(crop)))
        if not latex or len(latex) > 2000:
            return None
        return latex
    except Exception as exc:
        _ENGINE_ERRORS["pix2tex_runtime"] = str(exc)
        return None


def _join_ocr_lines(lines: List[Dict[str, Any]], page_image) -> Tuple[str, List[Dict[str, Any]]]:
    output: List[str] = []
    blocks: List[Dict[str, Any]] = []
    previous_y2 = None
    for line in lines:
        bbox = line["bbox"]
        text = line["text"]
        crop = _crop_with_padding(page_image, bbox)
        block_type = "text"
        rendered = text
        latex = None
        if _looks_like_formula(text, crop):
            latex = _recognize_formula(crop)
            if latex:
                block_type = "formula"
                rendered = f"${latex}$"
        if previous_y2 is not None:
            gap = bbox[1] - previous_y2
            median_height = max(1.0, bbox[3] - bbox[1])
            if gap > median_height * 0.9:
                output.append("")
        output.append(rendered)
        blocks.append({
            "type": block_type,
            "bbox": [round(v, 2) for v in bbox],
            "text": text,
            "latex": latex,
            "confidence": round(float(line.get("confidence", 0.0)), 4),
        })
        previous_y2 = max(previous_y2 or bbox[3], bbox[3])
    return "\n".join(output).strip(), blocks


def _ocr_page_image(page_image, page_number: int) -> Dict[str, Any]:
    if Image is None:
        raise RuntimeError("Thiếu Pillow")
    engine = _get_paddle_engine()
    import numpy as np
    image_array = np.asarray(page_image.convert("RGB"))
    # PaddleOCR 3.x dùng predict(image) và KHÔNG nhận tham số cls.
    # PaddleOCR 2.x dùng ocr(image, cls=True). Không fallback từ lỗi predict()
    # sang ocr(..., cls=True), vì ở PaddleOCR 3.x ocr() có thể chỉ là alias
    # của predict() và sẽ tiếp tục báo lỗi "unexpected keyword argument cls".
    predict_fn = getattr(engine, "predict", None)
    if callable(predict_fn):
        raw = predict_fn(image_array)
    else:
        ocr_fn = getattr(engine, "ocr", None)
        if not callable(ocr_fn):
            raise RuntimeError("PaddleOCR không có phương thức predict() hoặc ocr()")
        try:
            raw = ocr_fn(image_array, cls=True)
        except TypeError as exc:
            # Một số bản trung gian có ocr() nhưng đã bỏ tham số cls.
            if "cls" not in str(exc):
                raise
            raw = ocr_fn(image_array)
    lines = _paddle_result_to_lines(raw)
    markdown, blocks = _join_ocr_lines(lines, page_image)
    return {
        "page": page_number,
        "width": page_image.width,
        "height": page_image.height,
        "markdown": markdown,
        "blocks": blocks,
    }


def _render_pdf_pages(pdf_path: str, dpi: int):
    if fitz is None:
        raise RuntimeError("Thiếu PyMuPDF để đọc và render PDF")
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    try:
        for index, page in enumerate(doc):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            yield index + 1, page, image
    finally:
        doc.close()


def _native_text_is_usable(text: str) -> bool:
    text = text or ""
    visible = len(re.findall(r"[A-Za-zÀ-ỹ0-9]", text))
    bad = text.count("�") + len(re.findall(r"[-]", text))
    return visible >= 80 and bad <= max(2, visible * 0.02)


def _extract_native_page(page, page_number: int) -> Dict[str, Any]:
    text = page.get_text("text", sort=True).strip()
    blocks = []
    for item in page.get_text("blocks", sort=True):
        if len(item) < 5 or not str(item[4]).strip():
            continue
        blocks.append({
            "type": "text",
            "bbox": [round(float(v), 2) for v in item[:4]],
            "text": str(item[4]).strip(),
            "latex": None,
            "confidence": 1.0,
        })
    return {"page": page_number, "markdown": text, "blocks": blocks, "source": "pdf-text"}


def clean_text_and_images(text: str, images: Dict[str, str]) -> str:
    cleaned = text or ""
    cleaned = re.sub(r'(Câu\s+\d+\.?[:]?)', r'\n\n\1', cleaned)
    cleaned = re.sub(r'(Bài\s+\d+\.?[:]?)', r'\n\n\1', cleaned)
    cleaned = re.sub(r'(?m)^\s*([A-D]\.)\s*', r'\n\1 ', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "Hoang Tay Bac Local Math OCR",
        "version": "2.0.0",
        "uses_external_api": False,
        "endpoint": "POST /ocr",
        "export": "POST /export-docx",
    }


@app.get("/engine-status")
def engine_status():
    return {
        "external_api": False,
        "paddleocr_loaded": _PADDLE_ENGINE is not None,
        "formula_ocr_loaded": _FORMULA_ENGINE is not None,
        "formula_ocr_disabled": _env_bool("DISABLE_FORMULA_OCR", False),
        "use_gpu": _env_bool("USE_GPU", False),
        "errors": _ENGINE_ERRORS,
    }


@app.post("/ocr")
async def ocr_pdf_or_image(file: UploadFile = File(...)):
    """OCR hoàn toàn nội bộ: PDF/ảnh -> Markdown + LaTeX + block tọa độ, không gọi API ngoài."""
    filename = file.filename or "upload"
    lower_name = filename.lower()
    image_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
    is_pdf = lower_name.endswith(".pdf") or file.content_type == "application/pdf"
    is_image = lower_name.endswith(image_exts) or (file.content_type or "").startswith("image/")
    if not (is_pdf or is_image):
        raise HTTPException(status_code=400, detail="Chỉ nhận PDF hoặc ảnh JPG/PNG/JPEG/WEBP/TIFF")

    content = await file.read()
    max_bytes = int(os.getenv("MAX_UPLOAD_BYTES", "104857600"))
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File vượt giới hạn {max_bytes} byte")

    suffix = ".pdf" if is_pdf else (Path(lower_name).suffix or ".jpg")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        pages: List[Dict[str, Any]] = []
        dpi = int(os.getenv("OCR_DPI", "220"))
        force_ocr = _env_bool("FORCE_OCR", False)
        max_pages = int(os.getenv("MAX_PAGES", "0"))

        if is_image:
            if Image is None:
                raise RuntimeError("Thiếu Pillow")
            with Image.open(tmp_path) as src:
                image = src.convert("RGB")
            result = _ocr_page_image(image, 1)
            result["source"] = "local-paddleocr"
            pages.append(result)
        else:
            page_count = len(PdfReader(tmp_path).pages)
            if max_pages > 0 and page_count > max_pages:
                raise HTTPException(status_code=400, detail=f"PDF có {page_count} trang, vượt giới hạn {max_pages}")
            for page_number, pdf_page, image in _render_pdf_pages(tmp_path, dpi):
                native_text = pdf_page.get_text("text", sort=True)
                if not force_ocr and _native_text_is_usable(native_text):
                    page_result = _extract_native_page(pdf_page, page_number)
                    page_result.update({"width": image.width, "height": image.height})
                else:
                    page_result = _ocr_page_image(image, page_number)
                    page_result["source"] = "local-paddleocr"
                pages.append(page_result)

        joined = []
        for p in pages:
            joined.append(f"<!-- PAGE {p['page']} -->\n\n{p.get('markdown', '')}")
        text = "\n\n".join(joined).strip()
        formula_count = sum(1 for p in pages for b in p.get("blocks", []) if b.get("type") == "formula")
        return {
            "text": text,
            "cleaned_text": clean_text_and_images(text, {}),
            "images": {},
            "pages": len(pages),
            "file_type": "image" if is_image else "pdf",
            "engine": "local",
            "uses_external_api": False,
            "formula_count": formula_count,
            "page_results": pages,
            "engine_errors": _ENGINE_ERRORS,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi OCR nội bộ: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def _safe_filename(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_\-.]+", "-", name or "ket-qua-ocr").strip("-_.")
    return name or "ket-qua-ocr"


def _decode_image_to_file(img_id: str, b64: str, img_dir: Path) -> Optional[Path]:
    try:
        raw = b64.split(",", 1)[1] if b64.startswith("data:") and "," in b64 else b64
        data = base64.b64decode(raw)
        ext = Path(img_id).suffix.lower() or ".jpg"
        if ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
            ext = ".jpg"
        out = img_dir / (Path(img_id).stem + ext)
        out.write_bytes(data)
        return out
    except Exception:
        return None




def _normalize_math_for_pandoc(md: str) -> str:
    """Chuẩn hóa mọi cú pháp toán phổ biến về dạng Pandoc chắc chắn tạo OMML.

    Hỗ trợ: $...$, $$...$$, \(...\), \[...\] và các môi trường LaTeX
    như cases, aligned, matrix khi OCR trả về mà thiếu dấu bao công thức.
    """
    md = (md or "").replace("\r\n", "\n").replace("\r", "\n")

    # Bảo vệ code fence để không biến ví dụ mã nguồn thành Equation.
    protected = []
    def keep_code(m):
        protected.append(m.group(0))
        return f"@@CODE_BLOCK_{len(protected)-1}@@"
    md = re.sub(r"```[\s\S]*?```", keep_code, md)

    # Chuẩn hóa MathJax delimiters sang dollar math mà Pandoc xử lý ổn định nhất.
    md = re.sub(r"\\\[([\s\S]*?)\\\]", lambda m: "\n\n$$\n" + _clean_latex_piece_for_docx(m.group(1)) + "\n$$\n\n", md)
    md = re.sub(r"\\\(([\s\S]*?)\\\)", lambda m: "$" + _clean_latex_piece_for_docx(m.group(1)).replace("\n", " ") + "$", md)

    # Nếu OCR trả về môi trường toán mà không có delimiters, tự bọc thành display equation.
    envs = r"(?:cases|aligned|alignedat|array|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|gathered|split)"
    env_pat = re.compile(r"(\\begin\{" + envs + r"\}[\s\S]*?\\end\{" + envs + r"\})")
    chunks = re.split(r"(\$\$[\s\S]*?\$\$|(?<!\$)\$(?!\$)[^\n$]+?(?<!\$)\$(?!\$))", md)
    for i in range(0, len(chunks), 2):
        chunks[i] = env_pat.sub(lambda m: "\n\n$$\n" + _clean_latex_piece_for_docx(m.group(1)) + "\n$$\n\n", chunks[i])
    md = "".join(chunks)

    # Làm sạch nội dung trong display math và inline math.
    md = re.sub(r"\$\$([\s\S]*?)\$\$", lambda m: "\n\n$$\n" + _clean_latex_piece_for_docx(m.group(1)) + "\n$$\n\n" if _clean_latex_piece_for_docx(m.group(1)) else "", md)
    md = re.sub(r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)", lambda m: "$" + _clean_latex_piece_for_docx(m.group(1)).replace("\n", " ") + "$", md)

    for i, block in enumerate(protected):
        md = md.replace(f"@@CODE_BLOCK_{i}@@", block)
    return re.sub(r"\n{4,}", "\n\n", md).strip() + "\n"


def _audit_docx_equations(docx_path: Path) -> Dict[str, Any]:
    """Kiểm tra DOCX thực sự chứa Word Equation (OMML), không còn LaTeX thô."""
    with zipfile.ZipFile(docx_path, 'r') as z:
        xml = z.read('word/document.xml').decode('utf-8', errors='ignore')
    equation_count = len(re.findall(r'<m:oMath(?:Para)?\b', xml))
    text_nodes = re.findall(r'<w:t[^>]*>([\s\S]*?)</w:t>', xml)
    visible = html_lib.unescape(' '.join(text_nodes))
    raw_patterns = [r'\\frac\s*\{', r'\\sqrt(?:\[[^]]*\])?\s*\{', r'\\begin\{(?:cases|aligned|matrix|pmatrix|bmatrix)', r'\$\$']
    raw_hits = [pat for pat in raw_patterns if re.search(pat, visible)]
    return {"equation_count": equation_count, "raw_latex_patterns": raw_hits}


def _ensure_docx_equations_are_real(docx_path: Path) -> Dict[str, Any]:
    audit = _audit_docx_equations(docx_path)
    if audit["raw_latex_patterns"]:
        raise RuntimeError("Word vẫn còn LaTeX thô thay vì Equation: " + ", ".join(audit["raw_latex_patterns"]))
    return audit

def _prepare_markdown_for_docx(content: str, images: Dict[str, str], workdir: Path) -> str:
    """Chuẩn hóa Markdown để Pandoc chuyển $...$/$$...$$ thành Word Equation thật (OMML)."""
    md = content or ""

    # Bỏ vài ký hiệu Markdown thừa do OCR để Word gọn hơn.
    md = re.sub(r"^\s*```.*?$", "", md, flags=re.MULTILINE)
    md = re.sub(r"\*\*\s*(Lời\s*giải\s*:?)\s*\*\*", r"\n\n**\1**\n", md, flags=re.I)

    img_dir = workdir / "images"
    img_dir.mkdir(exist_ok=True)
    for img_id, b64 in (images or {}).items():
        img_path = _decode_image_to_file(img_id, b64, img_dir)
        if not img_path:
            continue
        rel = img_path.relative_to(workdir).as_posix()
        md_img = f"\n\n![{img_id}]({rel})\n\n"
        patterns = [
            r"\[\s*HÌNH\s*:\s*" + re.escape(img_id) + r"\s*\]",
            r"\[\s*Hình\s*:\s*" + re.escape(img_id) + r"\s*\]",
            re.escape(img_id),
        ]
        for pat in patterns:
            md = re.sub(pat, md_img, md, flags=re.I)

    # Giảm lỗi bảng markdown OCR: bỏ hàng chỉ toàn --- nếu bị đứng riêng.
    md = re.sub(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", "", md, flags=re.MULTILINE)
    return _normalize_math_for_pandoc(md)

@app.post("/export-docx")
async def export_docx(payload: ExportDocxPayload):
    if not payload.content.strip():
        raise HTTPException(status_code=400, detail="Chưa có nội dung để xuất Word")

    pandoc_bin = os.getenv("PANDOC_PATH") or shutil.which("pandoc")
    if not pandoc_bin:
        raise HTTPException(
            status_code=500,
            detail="Server chưa có Pandoc nên chưa xuất được Word Equation thật. Cần cài pandoc hoặc đặt biến PANDOC_PATH."
        )

    tmp_root = Path(tempfile.mkdtemp(prefix="docx_export_"))
    try:
        md = _prepare_markdown_for_docx(payload.content, payload.images, tmp_root)
        md_path = tmp_root / "input.md"
        docx_path = tmp_root / f"{uuid.uuid4().hex}.docx"
        md_path.write_text(md, encoding="utf-8")

        cmd = [
            pandoc_bin,
            str(md_path),
            "-f", "markdown+tex_math_dollars+tex_math_single_backslash+pipe_tables",
            "-t", "docx",
            "--resource-path", str(tmp_root),
            "-o", str(docx_path),
        ]
        completed = subprocess.run(cmd, cwd=str(tmp_root), capture_output=True, text=True, timeout=120)
        if completed.returncode != 0 or not docx_path.exists():
            raise RuntimeError(completed.stderr or completed.stdout or "Pandoc không tạo được file docx")

        _add_visible_borders_to_docx(docx_path)
        _ensure_docx_equations_are_real(docx_path)
        filename = _safe_filename(payload.title or "ket-qua-ocr") + ".docx"
        return FileResponse(
            path=str(docx_path),
            filename=filename,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            background=None,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xuất Word: {e}")



def _strip_tags_for_detect(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html_lib.unescape(s).replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _variation_label_and_cells(line: str):
    """Nhận 1 dòng kiểu: x -∞ -1 1 +∞ / f'(x) + 0 - 0 / f(x) -∞ 2 -2 +∞."""
    text = _strip_tags_for_detect(line)
    if not text:
        return None
    text = (text.replace("−", "-")
                .replace("\\(", " ").replace("\\)", " ")
                .replace("$", " ").replace("\\,", " "))
    text = re.sub(r"\s+", " ", text).strip()
    m = re.match(r"^(x|f\s*['′]\s*\(\s*x\s*\)|f\s*\(\s*x\s*\)|y\s*['′]?|y)\b\s*(.*)$", text, re.I)
    if not m:
        return None
    label = re.sub(r"\s+", "", m.group(1))
    label = label.replace("′", "'")
    rest = m.group(2).strip()
    if label.lower() == "y":
        label = "y"
    parts = [label]
    if rest:
        # Tách các mốc/cell; giữ dấu vô cực và dấu + - thành cell riêng khi đứng riêng.
        rest = rest.replace("+∞", "+∞").replace("-∞", "-∞")
        parts += [p for p in re.split(r"\s+", rest) if p]
    return parts



def _generic_table_cells(line: str):
    """Nhận các dòng bảng số liệu và ép thành cell thật để Word có hàng/cột/kẻ bảng."""
    text = _strip_tags_for_detect(line)
    if not text:
        return None
    text = text.replace("−", "-").replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Tránh bắt nhầm dòng câu hỏi/văn bản thường.
    if re.match(r"^(Câu|Bài)\s+\d+", text, re.I):
        return None
    if text.endswith((".", "?", ":", "：")) and not re.search(r"\[[^\]]+\)", text):
        return None

    # Bảng có cột dạng khoảng: Thời gian (phút) [0; 20) [20; 40) ...
    intervals = re.findall(r"\[[^\]]+\)|\([^\)]+\)|\{[^\}]+\}", text)
    if len(intervals) >= 2:
        first_pos = min([text.find(x) for x in intervals if text.find(x) >= 0] or [0])
        label = text[:first_pos].strip()
        return ([label] if label else []) + intervals

    # Dòng dữ liệu dạng: Số học sinh 5 9 12 10 6
    m_nums = re.match(r"^(.+?)\s+((-?\d+(?:[,.]\d+)?)(?:\s+-?\d+(?:[,.]\d+)?){1,})$", text)
    if m_nums:
        label = m_nums.group(1).strip()
        nums = re.findall(r"-?\d+(?:[,.]\d+)?", m_nums.group(2))
        if label and len(nums) >= 2:
            return [label] + nums

    # Bảng có tab hoặc nhiều khoảng trắng rõ ràng.
    raw = _strip_tags_for_detect(line).replace("\u00a0", " ")
    if "\t" in raw:
        cells = [c.strip() for c in raw.split("\t") if c.strip()]
    else:
        cells = [c.strip() for c in re.split(r"\s{2,}", raw) if c.strip()]

    if len(cells) >= 3:
        return cells
    if len(cells) >= 2 and re.search(r"\[[^\]]+\)|\d", raw) and not raw.strip().endswith((".", "?", ":")):
        return cells
    return None


def _any_table_cells(line: str):
    return _variation_label_and_cells(line) or _generic_table_cells(line)

def _html_table_from_variation_rows(rows):
    parsed = []
    max_cols = 0
    for r in rows:
        cells = _any_table_cells(r)
        if not cells:
            continue
        parsed.append(cells)
        max_cols = max(max_cols, len(cells))
    if len(parsed) < 2:
        return "<br>".join(rows)
    for cells in parsed:
        while len(cells) < max_cols:
            cells.append("&nbsp;")
    out = ['<table class="latex-table">']
    for cells in parsed:
        out.append('<tr>')
        for i, c in enumerate(cells):
            c = c if c == "&nbsp;" else html_lib.escape(str(c))
            out.append(f'<td class="row-head">{c}</td>' if i == 0 else f'<td>{c}</td>')
        out.append('</tr>')
    out.append('</table>')
    return "".join(out)


def _convert_plain_variation_tables_in_fragment(fragment: str) -> str:
    """Chuyển các dòng bảng còn ở dạng chữ thành <table> trước khi xuất Word."""
    if not fragment:
        return fragment
    pieces = re.split(r"(<br\s*/?>|\n)", fragment, flags=re.I)
    lines, seps = [], []
    for i, p in enumerate(pieces):
        if re.fullmatch(r"<br\s*/?>|\n", p or "", flags=re.I):
            seps.append(p)
        else:
            lines.append(p)
    if len(lines) < 2:
        return fragment
    out = []
    buf = []

    def flush_buf():
        nonlocal buf
        if buf:
            out.append(_html_table_from_variation_rows(buf))
            buf = []

    for line in lines:
        if _any_table_cells(line):
            buf.append(line)
        else:
            flush_buf()
            if line.strip():
                out.append(line)
    flush_buf()
    return "<br>".join(out)


def _convert_plain_variation_tables_in_html(html: str) -> str:
    # Xử lý trong từng thẻ p/div trước, tránh phá cấu trúc ảnh/table đã có.
    def repl_block(m):
        tag, attrs, inner = m.group(1), m.group(2) or "", m.group(3)
        if "<table" in inner.lower() or "<img" in inner.lower():
            return m.group(0)
        fixed = _convert_plain_variation_tables_in_fragment(inner)
        return f"<{tag}{attrs}>{fixed}</{tag}>"
    html = re.sub(r"<(p|div)([^>]*)>(.*?)</\1>", repl_block, html or "", flags=re.I|re.S)
    return html


def _clean_latex_piece_for_docx(s: str) -> str:
    """Làm sạch LaTeX nằm trong HTML preview trước khi đưa cho Pandoc.
    Lỗi hay gặp: marked.js biến xuống dòng trong $$...$$ thành <br>, khiến Pandoc xuất nguyên $$ ra Word.
    """
    s = s or ""
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"</p>\s*<p[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_lib.unescape(s).replace("\xa0", " ")
    # Chuẩn hóa vài lệnh LaTeX phổ biến nếu bị nhân đôi slash khi đi qua HTML/JSON.
    for cmd in ["left","right","sqrt","frac","widehat","tan","approx","circ","Rightarrow","le","ge","in","notin"]:
        s = s.replace("\\\\" + cmd, "\\" + cmd)
    s = re.sub(r"\n{2,}", "\n", s).strip()
    return s


def _fix_latex_math_blocks_for_docx(html: str) -> str:
    """Sửa công thức trước khi Pandoc đọc HTML.
    Nếu trong $$...$$ có thẻ <br>, Pandoc thường xuất nguyên LaTeX ra Word.
    Hàm này đổi về $$\\n...\\n$$ sạch để Word nhận Equation.
    """
    if not html:
        return html

    def repl_display(m):
        latex = _clean_latex_piece_for_docx(m.group(1))
        if not latex:
            return ""
        return "\n<p>$$\n" + latex + "\n$$</p>\n"

    html = re.sub(r"\$\$([\s\S]*?)\$\$", repl_display, html)

    def repl_bracket(m):
        latex = _clean_latex_piece_for_docx(m.group(1))
        if not latex:
            return ""
        return "\n<p>$$\n" + latex + "\n$$</p>\n"

    html = re.sub(r"\\\[([\s\S]*?)\\\]", repl_bracket, html)

    def repl_inline_paren(m):
        latex = _clean_latex_piece_for_docx(m.group(1)).replace("\n", " ")
        return r"\(" + latex + r"\)"

    html = re.sub(r"\\\(([\s\S]*?)\\\)", repl_inline_paren, html)
    return html


def _prepare_preview_html_for_docx(html: str, workdir: Path) -> str:
    """Nhận đúng HTML phần xem trước, tách data:image ra file thật để Pandoc không lặp/không mất ảnh."""
    html = html or ""

    # FIX: Không để CSS/JS/head bị Pandoc đọc thành chữ và in lên đầu file Word.
    # Lỗi trước đây: phần <style>body{...}</style> bị chuyển thành văn bản thường trong DOCX.
    html = re.sub(r"<script[^>]*>[\s\S]*?</script>", "", html, flags=re.I)
    html = re.sub(r"<style[^>]*>[\s\S]*?</style>", "", html, flags=re.I)
    html = re.sub(r"<!doctype[^>]*>", "", html, flags=re.I)
    html = re.sub(r"<head[^>]*>[\s\S]*?</head>", "", html, flags=re.I)
    html = re.sub(r"</?(?:html|body)[^>]*>", "", html, flags=re.I)

    # Quan trọng: sửa công thức trước khi Pandoc đọc HTML. Nếu trong $$...$$ có <br>, Word sẽ hiện nguyên LaTeX.
    html = _fix_latex_math_blocks_for_docx(html)
    html = _convert_plain_variation_tables_in_html(html)
    img_dir = workdir / "preview_images"
    img_dir.mkdir(exist_ok=True)

    html = re.sub(r"\[\s*HÌNH\s*:?\s*\]", "", html, flags=re.I)
    html = re.sub(r"^\s*\]\s*$", "", html, flags=re.M)

    def repl_img(match):
        before, src, after = match.group(1), match.group(2), match.group(3)
        if not src.startswith("data:image"):
            return match.group(0)
        try:
            header, raw = src.split(",", 1)
            ext = ".png"
            if "jpeg" in header or "jpg" in header:
                ext = ".jpg"
            elif "gif" in header:
                ext = ".gif"
            elif "webp" in header:
                ext = ".webp"
            data = base64.b64decode(raw)
            out = img_dir / f"img_{uuid.uuid4().hex}{ext}"
            out.write_bytes(data)
            rel = out.relative_to(workdir).as_posix()
            return f'<img{before} src="{rel}"{after}>'
        except Exception:
            return ""

    html = re.sub(r"<img([^>]*?)\s+src=[\"']([^\"']+)[\"']([^>]*)>", repl_img, html, flags=re.I)
    html = re.sub(r"(?im)^\s*img-\d+\.(?:jpe?g|png|webp)\s*$", "", html)

    style = """
    <style>
      body{font-family:Arial, sans-serif;font-size:12pt;line-height:1.25;color:#111827;}
      p{margin:2px 0;}
      img{max-width:55%;display:block;margin:8px auto;border:0;}
      table{border-collapse:collapse !important;border:1px solid #334155 !important;margin:10px 0 !important;width:auto !important;}
      tr{border:1px solid #334155 !important;}
      td,th{border:1px solid #334155 !important;padding:6px 10px !important;text-align:center !important;vertical-align:middle !important;min-width:40px;}
      .latex-table{border-collapse:collapse !important;border:1px solid #334155 !important;}
      .latex-table td,.latex-table th{border:1px solid #334155 !important;}
      .row-head{font-weight:700;background:#f8fafc;}
      .solution-title{display:block;width:100%;text-align:center;color:#0f3d91;font-size:13pt;font-weight:700;margin:8px 0 6px;}
    </style>
    """

    if "<html" not in html.lower():
        html = f'<!doctype html><html><head><meta charset="utf-8">{style}</head><body>{html}</body></html>'
    elif "</head>" in html.lower():
        html = re.sub(r"</head>", style + "</head>", html, count=1, flags=re.I)
    return html


def _add_visible_borders_to_docx(docx_path: Path):
    """Ép tất cả bảng trong DOCX có đường kẻ rõ, vì Pandoc đôi khi tạo bảng nhưng Word không hiện border."""
    tmp_dir = docx_path.parent / (docx_path.stem + "_unzipped")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(docx_path, 'r') as z:
        z.extractall(tmp_dir)
    document_xml = tmp_dir / 'word' / 'document.xml'
    if not document_xml.exists():
        return
    import xml.etree.ElementTree as ET
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    ET.register_namespace('w', ns['w'])
    tree = ET.parse(document_xml)
    root = tree.getroot()
    W = '{%s}' % ns['w']
    changed = False
    for tbl in root.findall('.//w:tbl', ns):
        tblPr = tbl.find('w:tblPr', ns)
        if tblPr is None:
            tblPr = ET.Element(W + 'tblPr')
            tbl.insert(0, tblPr)
        old = tblPr.find('w:tblBorders', ns)
        if old is not None:
            tblPr.remove(old)
        borders = ET.Element(W + 'tblBorders')
        for name in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
            el = ET.SubElement(borders, W + name)
            el.set(W + 'val', 'single')
            el.set(W + 'sz', '8')
            el.set(W + 'space', '0')
            el.set(W + 'color', '334155')
        tblPr.append(borders)
        changed = True
    if changed:
        tree.write(document_xml, encoding='utf-8', xml_declaration=True)
        new_docx = docx_path.parent / (docx_path.stem + '_bordered.docx')
        with zipfile.ZipFile(new_docx, 'w', zipfile.ZIP_DEFLATED) as zout:
            for f in tmp_dir.rglob('*'):
                if f.is_file():
                    zout.write(f, f.relative_to(tmp_dir).as_posix())
        shutil.move(str(new_docx), str(docx_path))
    shutil.rmtree(tmp_dir, ignore_errors=True)



def _html_preview_to_markdown_for_pandoc(html: str) -> str:
    """Đổi HTML phần xem trước về Markdown để Pandoc nhận $$...$$ thành Word Equation thật.
    Lý do: Pandoc đọc HTML thường giữ $$ dưới dạng chữ; đọc Markdown thì chuyển đúng sang OMML.
    Hàm này vẫn giữ bảng bằng pipe table và giữ ảnh bằng Markdown image.
    """
    html = html or ""

    # FIX chắc chắn lần 2: xóa CSS/JS/head trước khi bỏ tag HTML.
    # Nếu không xóa ở đây, nội dung trong <style> sẽ còn lại thành chữ ở đầu Word.
    html = re.sub(r"<script[^>]*>[\s\S]*?</script>", "", html, flags=re.I)
    html = re.sub(r"<style[^>]*>[\s\S]*?</style>", "", html, flags=re.I)
    html = re.sub(r"<head[^>]*>[\s\S]*?</head>", "", html, flags=re.I)

    # Chuyển các bảng HTML thành bảng Markdown pipe table để Word có hàng/cột thật.
    def repl_table(m):
        table_html = m.group(0)
        rows = []
        for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S):
            cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)
            row = []
            for c in cells:
                c = re.sub(r"<br\s*/?>", " ", c, flags=re.I)
                c = re.sub(r"<[^>]+>", " ", c)
                c = html_lib.unescape(c).replace("\xa0", " ")
                c = re.sub(r"\s+", " ", c).strip()
                c = c.replace("|", r"\|")
                row.append(c or " ")
            if row:
                rows.append(row)

        if not rows:
            return ""

        max_cols = max(len(r) for r in rows)
        for r in rows:
            while len(r) < max_cols:
                r.append(" ")

        header = rows[0]
        out = []
        out.append("| " + " | ".join(header) + " |")
        out.append("| " + " | ".join(["---"] * max_cols) + " |")
        for r in rows[1:]:
            out.append("| " + " | ".join(r) + " |")
        return "\n\n" + "\n".join(out) + "\n\n"

    html = re.sub(r"<table\b[\s\S]*?</table>", repl_table, html, flags=re.I)

    # Ảnh: giữ đường dẫn ảnh tương đối đã được tách ra ở _prepare_preview_html_for_docx.
    def repl_img(m):
        tag = m.group(0)
        src_m = re.search(r"\bsrc=[\"']([^\"']+)[\"']", tag, flags=re.I)
        if not src_m:
            return ""
        src = src_m.group(1)
        return "\n\n![](" + src + ")\n\n"

    html = re.sub(r"<img\b[^>]*>", repl_img, html, flags=re.I)

    # Chuyển danh sách HTML sang Markdown không cần bs4.
    def _convert_lists(src):
        # Preserve ordered list numbering for pandoc
        def ol_repl(m):
            inner=m.group(1)
            items=re.findall(r'<li[^>]*>(.*?)</li>',inner,flags=re.I|re.S)
            out=[]
            for i,it in enumerate(items,1):
                out.append(f"\n{i}. "+re.sub(r'<[^>]+>','',it).strip())
            return "\n".join(out)
        src=re.sub(r'<ol[^>]*>(.*?)</ol>',ol_repl,src,flags=re.I|re.S)
        def ul_repl(m):
            inner=m.group(1)
            items=re.findall(r'<li[^>]*>(.*?)</li>',inner,flags=re.I|re.S)
            return "\n".join(["\n- "+re.sub(r'<[^>]+>','',it).strip() for it in items])
        src=re.sub(r'<ul[^>]*>(.*?)</ul>',ul_repl,src,flags=re.I|re.S)
        src=re.sub(r'</?li[^>]*>','',src,flags=re.I)
        return src
    html=_convert_lists(html)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.I)
    html = re.sub(r"</li>", "\n", html, flags=re.I)
    html = re.sub(r"</?(ol|ul)\b[^>]*>", "\n", html, flags=re.I)
    html = re.sub(r"</(p|div|h1|h2|h3|h4|h5|h6)>", "\n\n", html, flags=re.I)
    html = re.sub(r"<(p|div|h1|h2|h3|h4|h5|h6)\b[^>]*>", "\n", html, flags=re.I)

    # Bỏ tag còn lại, giữ text.
    md = re.sub(r"<[^>]+>", "", html)
    md = html_lib.unescape(md).replace("\xa0", " ")

    # Sửa lỗi phổ biến: $$ bị tách dòng/paragraph riêng. Gom lại thành block math chuẩn.
    md = re.sub(r"(?m)^\s*\$\$\s*$", "$$", md)
    md = re.sub(r"\$\$\s*\n\s*\$\$", "", md)  # bỏ block rỗng $$ $$
    md = re.sub(r"\$\$\s*([^\n$][\s\S]*?)\s*\$\$", lambda m: "\n\n$$\n" + _clean_latex_piece_for_docx(m.group(1)) + "\n$$\n\n", md)

    # Chuyển \[...\] thành $$...$$ để Pandoc Markdown nhận chắc chắn.
    md = re.sub(
        r"\\\[([\s\S]*?)\\\]",
        lambda m: "\n\n$$\n" + _clean_latex_piece_for_docx(m.group(1)) + "\n$$\n\n",
        md,
    )

    # Chuyển các công thức dạng \( ... \) về inline math sạch.
    md = re.sub(
        r"\\\(([\s\S]*?)\\\)",
        lambda m: r"\(" + _clean_latex_piece_for_docx(m.group(1)).replace("\n", " ") + r"\)",
        md,
    )

    # Nếu OCR tạo block kiểu:
    # $$
    # công thức
    # $$
    # thì giữ; nếu có dòng $$ lẻ không đóng, xóa để không hiện ra Word.
    lines = md.splitlines()
    fixed = []
    in_math = False
    math_buf = []
    for line in lines:
        if line.strip() == "$$":
            if not in_math:
                in_math = True
                math_buf = []
            else:
                latex = _clean_latex_piece_for_docx("\n".join(math_buf))
                if latex:
                    fixed.append("")
                    fixed.append("$$")
                    fixed.append(latex)
                    fixed.append("$$")
                    fixed.append("")
                in_math = False
                math_buf = []
            continue
        if in_math:
            math_buf.append(line)
        else:
            fixed.append(line)
    # Nếu còn $$ mở mà không đóng thì đưa nội dung ra text thường, bỏ dấu $$ để Word không hiện $$.
    if in_math and math_buf:
        fixed.extend(math_buf)

    md = "\n".join(fixed)

    # Dọn khoảng trắng quá nhiều nhưng không phá bảng/công thức.
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{4,}", "\n\n", md).strip() + "\n"
    return _normalize_math_for_pandoc(md)

@app.post("/export-docx-preview")
async def export_docx_preview(payload: ExportPreviewHtmlPayload):
    if not payload.html.strip():
        raise HTTPException(status_code=400, detail="Chưa có nội dung xem trước để xuất Word")

    pandoc_bin = os.getenv("PANDOC_PATH") or shutil.which("pandoc")
    if not pandoc_bin:
        raise HTTPException(status_code=500, detail="Server chưa có Pandoc nên chưa xuất được Word. Cần cài pandoc hoặc đặt biến PANDOC_PATH.")

    tmp_root = Path(tempfile.mkdtemp(prefix="docx_preview_export_"))
    try:
        html = _prepare_preview_html_for_docx(payload.html, tmp_root)

        # QUAN TRỌNG:
        # Không cho Pandoc đọc trực tiếp HTML khi có $$...$$, vì dễ bị xuất nguyên LaTeX ra Word.
        # Đổi sang Markdown rồi dùng tex_math_dollars để Pandoc tạo Word Equation thật.
        md = _html_preview_to_markdown_for_pandoc(html)
        md_path = tmp_root / "preview.md"
        docx_path = tmp_root / f"{uuid.uuid4().hex}.docx"
        md_path.write_text(md, encoding="utf-8")
        cmd = [
            pandoc_bin,
            str(md_path),
            "-f", "markdown+tex_math_dollars+tex_math_single_backslash+pipe_tables",
            "-t", "docx",
            "--resource-path", str(tmp_root),
            "-o", str(docx_path),
        ]
        completed = subprocess.run(cmd, cwd=str(tmp_root), capture_output=True, text=True, timeout=120)
        if completed.returncode != 0 or not docx_path.exists():
            raise RuntimeError(completed.stderr or completed.stdout or "Pandoc không tạo được file docx")
        _add_visible_borders_to_docx(docx_path)
        _ensure_docx_equations_are_real(docx_path)
        filename = _safe_filename(payload.title or "ket-qua-ocr") + ".docx"
        return FileResponse(path=str(docx_path), filename=filename, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", background=None)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xuất Word từ phần xem trước: {e}")

