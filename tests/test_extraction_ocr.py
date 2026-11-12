"""OCR tests: a photo or a scan of a report is read, and nothing is vouched for.

The central test mirrors :func:`tests.test_extraction.test_extraction_round_trips_every_demo_report`.
Each demo report is rendered to a PNG, so the extractor gets **only pixels**, never the PDF's
text layer, and every value it reads must equal the record the report was generated from.

A photograph is not a clean render, so a second test blurs and tilts the image. There the
rule is stricter in one direction and looser in the other: a value may be missed (it is left
blank for the person to fill in), but no value may ever be read wrong.

Measured when this file was written (12 demo reports, 150 dpi renders): 228 of 228 values
read from the clean images, 225 of 228 from the blurred and tilted copies, and none wrong in
either set.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from config import MODELS_DIR
from ml.extraction import ocr
from ml.extraction.extractor import OCR_NOTE, _respace, extract, read_document
from ml.extraction.ocr import DocumentError
from ml.reports.demo_report import build_report

DISEASES = ("kidney", "heart", "diabetes")


def _cases(disease: str) -> list[dict]:
    return json.loads(
        (MODELS_DIR / disease / "samples.json").read_text(encoding="utf-8")
    )["cases"]


def _render(disease: str, case: dict, tmp_path: Path) -> Image.Image:
    """The report as a page image, built fresh so a stale committed PDF cannot mislead."""
    pdf_path = build_report(disease, case, tmp_path / f"{case['id']}.pdf")
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return pdf[0].render(scale=ocr.RENDER_DPI / 72).to_pil().convert("RGB")
    finally:
        pdf.close()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _photo_like(img: Image.Image) -> Image.Image:
    """Tilted two degrees and softly blurred, as a hand-held phone photo is."""
    return img.rotate(2.0, expand=True, fillcolor="white").filter(ImageFilter.GaussianBlur(1.0))


# --- the central test ------------------------------------------------------------------


@pytest.mark.parametrize("disease", DISEASES)
def test_ocr_round_trips_every_demo_report_image(disease, tmp_path):
    """Read from pixels alone; every value must equal the record it was rendered from."""
    for case in _cases(disease):
        result = extract(disease, _png(_render(disease, case, tmp_path)))
        source = case["features"]
        mismatched = {
            f.name: (source[f.name], f.value)
            for f in result.fields
            if source[f.name] != f.value
        }
        assert not mismatched, f"{case['id']} mis-read from the image: {mismatched}"
        assert result.source == "image"


@pytest.mark.parametrize("disease", DISEASES)
def test_a_photo_may_miss_a_value_but_never_misreads_one(disease, tmp_path):
    case = _cases(disease)[0]
    result = extract(disease, _png(_photo_like(_render(disease, case, tmp_path))))
    source = case["features"]
    wrong = {
        f.name: (source[f.name], f.value)
        for f in result.fields
        if f.value is not None and f.value != source[f.name]
    }
    assert not wrong, f"{case['id']} photo produced wrong values: {wrong}"
    read = sum(f.value is not None for f in result.fields)
    expected = sum(v is not None for v in source.values())
    # The measured floor is 20 of 21 (diabetes); half would mean the reader has regressed.
    assert read >= expected / 2


# --- everything read by OCR is marked for checking -----------------------------------


def test_every_value_read_by_ocr_is_marked_for_checking(tmp_path):
    case = _cases("kidney")[0]
    result = extract("kidney", _png(_render("kidney", case, tmp_path)))
    read = [f for f in result.fields if f.value is not None]
    assert read
    assert all(f.status == "needs_review" for f in read)
    assert all(OCR_NOTE in f.note for f in read)
    assert result.n_found == 0  # nothing from a photo is presented as confidently found
    assert any("photo or scan" in w for w in result.warnings)
    assert "OCR" in result.note


def test_a_scanned_pdf_with_no_text_layer_is_read_by_ocr(tmp_path):
    """A PDF made only of a page image, which is what a scanner produces."""
    case = _cases("heart")[0]
    img = _render("heart", case, tmp_path)
    path = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.drawImage(ImageReader(img), 0, 0, width=A4[0], height=A4[1])
    c.showPage()
    c.save()

    result = extract("heart", path.read_bytes())
    assert result.source == "pdf_scan"
    source = case["features"]
    assert {f.name: f.value for f in result.fields} == source


def test_a_text_pdf_is_still_read_without_ocr(tmp_path):
    case = _cases("kidney")[0]
    data = build_report("kidney", case, tmp_path / "r.pdf").read_bytes()
    result = extract("kidney", data)
    assert result.source == "pdf_text"
    assert result.n_found > 0  # text-layer values are not demoted to needs_review


# --- refusals ----------------------------------------------------------------------


def test_a_blank_image_reads_nothing_and_says_so():
    result = extract("kidney", _png(Image.new("RGB", (1200, 1600), "white")))
    assert all(f.value is None for f in result.fields)
    assert any("no text could be read" in w.lower() for w in result.warnings)


def test_an_oversized_image_is_refused_before_it_is_decoded(monkeypatch):
    monkeypatch.setattr(ocr, "MAX_PIXELS", 100)
    with pytest.raises(DocumentError, match="larger than this service reads"):
        extract("kidney", _png(Image.new("RGB", (20, 20), "white")))


def test_a_truncated_image_is_refused():
    with pytest.raises(DocumentError):
        extract("kidney", b"\x89PNG\r\n\x1a\n")


def test_a_file_that_is_neither_pdf_nor_image_is_refused():
    with pytest.raises(DocumentError, match="not a PDF or an image"):
        read_document(b"GIF89a not supported")


# --- label restoration -------------------------------------------------------------


def test_a_label_ocr_ran_together_is_restored():
    assert _respace("kidney", ["Packedcellvolume", "31 %"]) == "packed cell volume 31 %"


def test_a_label_split_across_boxes_is_restored():
    line = _respace("diabetes", ["Seriousdifficultywalking", "orclimbingstairs", "No"])
    assert line == "serious difficulty walking or climbing stairs No"


def test_a_label_fused_to_its_value_is_split():
    assert _respace("kidney", ["Haemoglobin9.6g/dL"]) == "haemoglobin 9.6g/dL"


def test_a_label_is_not_carved_out_of_a_longer_word():
    """'Agent' starts with 'age' but is not the Age field."""
    assert _respace("kidney", ["Agent", "12"]) == "Agent 12"


def test_a_run_together_coded_answer_still_resolves_to_its_option(tmp_path):
    """OCR's 'Probableordefiniteleftventricularhypertrophy' is an exact option, unspaced."""
    case = next(c for c in _cases("heart") if c["features"]["restecg"] == 2)
    result = extract("heart", _png(_render("heart", case, tmp_path)))
    field = next(f for f in result.fields if f.name == "restecg")
    assert field.value == 2
