"""Optical character recognition for photographed or scanned reports.

The extractor matches labels against text lines. A text-layer PDF supplies those lines
directly; a photograph or a scanned PDF does not, so this module produces the same thing
from pixels:

    image -> text boxes (RapidOCR: PP-OCR detection + recognition models, ONNX, CPU)
          -> skew estimated from the boxes themselves and removed
          -> boxes grouped into lines by vertical position, ordered left to right
          -> per line, the box texts as separate segments

Segments are kept apart rather than joined because OCR often drops the spaces inside a
printed label ("Packedcellvolume"). The extractor uses the segment boundaries to restore
a label safely; it never needs to guess where one word ends.

Nothing here decides what a value means. The output feeds the same schema-bound matcher
as a text-layer PDF, and every value that arrives this way is marked for the person to
check, because OCR can misread a character.
"""
from __future__ import annotations

import io
import math
import threading
from functools import lru_cache
from statistics import median

# Rendering resolution for scanned PDF pages. Measured on the demo reports: 150 dpi reads
# every label and value, and takes roughly half the time of 200 dpi.
RENDER_DPI = 150
# A photograph's longest side is reduced to this before recognition. Phone cameras produce
# 4000 px and more; text on a lab report stays legible well below that, and recognition time
# grows with the pixel count.
MAX_SIDE = 2400
# Refuse images whose header claims more pixels than this, before decoding them, so a small
# file that decompresses to an enormous bitmap cannot exhaust memory.
MAX_PIXELS = 40_000_000
# A lab report is a few pages. Recognising every page of a long scan would hold the request
# for minutes, so only the first pages are read and the response says so.
MAX_OCR_PAGES = 5

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class DocumentError(ValueError):
    """A document that cannot be read. The message is written for the person uploading it."""


def is_image(data: bytes) -> bool:
    return (
        data.startswith(PNG_MAGIC)
        or data.startswith(JPEG_MAGIC)
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


@lru_cache(maxsize=1)
def _engine():
    # Imported lazily: the models load on the first OCR request, not when the API starts.
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


# One recognition at a time. The engine is shared, and serialising it keeps memory bounded
# when several uploads arrive together.
_LOCK = threading.Lock()


def _open_image(data: bytes):
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError) as exc:
        raise DocumentError(
            "This image could not be opened. It may be damaged or in a format other than "
            "JPG, PNG or WebP."
        ) from exc
    width, height = img.size  # read from the header; nothing is decoded yet
    if width * height > MAX_PIXELS:
        raise DocumentError(
            f"This image is {width} x {height} pixels, which is larger than this service "
            "reads. Please upload a smaller photo."
        )
    try:
        # A phone stores its rotation in EXIF rather than in the pixels.
        img = ImageOps.exif_transpose(img).convert("RGB")
    except OSError as exc:
        raise DocumentError(
            "This image could not be read completely. It may be truncated or damaged."
        ) from exc
    longest = max(img.size)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        img = img.resize((round(img.width * scale), round(img.height * scale)))
    return img


def _boxes(img) -> list[tuple[list[list[float]], str]]:
    import numpy as np

    with _LOCK:
        result, _ = _engine()(np.asarray(img), use_cls=False)
    return [(box, text) for box, text, _score in (result or []) if text.strip()]


def _lines_from_boxes(boxes: list[tuple[list[list[float]], str]]) -> list[list[str]]:
    """Group text boxes into lines, left to right, after removing the page's skew.

    A photo taken slightly off-straight puts a value lower (or higher) than its label by
    more than the height of a line, so grouping on raw y-coordinates would split them. The
    angle of each long box's top edge measures the skew directly; their median is removed.
    """
    if not boxes:
        return []
    angles, heights = [], []
    for box, _ in boxes:
        (x0, y0), (x1, y1), _, (_, y3) = box
        width, height = math.hypot(x1 - x0, y1 - y0), abs(y3 - y0)
        heights.append(max(height, 1.0))
        if width > 2 * height:  # short boxes give a noisy angle
            angles.append(math.atan2(y1 - y0, x1 - x0))
    skew = median(angles) if angles else 0.0
    cos, sin = math.cos(skew), math.sin(skew)
    tolerance = 0.5 * median(heights)

    placed = []
    for box, text in boxes:
        cx = sum(p[0] for p in box) / 4
        cy = sum(p[1] for p in box) / 4
        placed.append((-sin * cx + cos * cy, cos * cx + sin * cy, text))  # (y', x', text)
    placed.sort()

    lines: list[list[tuple[float, float, str]]] = []
    for item in placed:
        if lines:
            current = lines[-1]
            mean_y = sum(i[0] for i in current) / len(current)
            if abs(item[0] - mean_y) <= tolerance:
                current.append(item)
                continue
        lines.append([item])
    return [[text for _, _, text in sorted(line, key=lambda i: i[1])] for line in lines]


def image_lines(data: bytes) -> list[tuple[int, list[str]]]:
    """``(page, segments)`` for every text line of a photographed or scanned page image."""
    return [(1, segments) for segments in _lines_from_boxes(_boxes(_open_image(data)))]


def scanned_pdf_lines(data: bytes) -> tuple[list[tuple[int, list[str]]], int]:
    """``(page, segments)`` lines of a PDF with no text layer, and the number of pages read."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        n_read = min(len(pdf), MAX_OCR_PAGES)
        out: list[tuple[int, list[str]]] = []
        for index in range(n_read):
            img = pdf[index].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
            out.extend((index + 1, segments) for segments in _lines_from_boxes(_boxes(img)))
        return out, n_read
    finally:
        pdf.close()
