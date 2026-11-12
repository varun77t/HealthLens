"""Deterministic extraction of model fields from a report: a PDF, a scan or a photograph.

No LLM. For documents with a label/value layout, pattern matching against the model's own
schema is more reliable than a language model and cannot hallucinate a value — which is the
property that matters most here.

The pipeline:

    PDF bytes -> words with positions (pdfplumber)
              -> lines, grouped by vertical position
    (a scanned PDF or a photo has no words to read, so ml.extraction.ocr produces the
     lines from the pixels instead; everything below is shared)
              -> longest-alias label match at the start of a line
              -> value text = the remainder of the line
              -> parse against THAT field's schema (number, or one of its coded options)
              -> ExtractedField with page, confidence and status

Three rules hold throughout:

* **Nothing is invented.** A field whose label is not found, or whose value will not parse,
  comes back ``missing`` with ``value=None``. There is no fallback to a median, a mode or a
  plausible-looking number.
* **A coded field can only take a level the model was trained on**, because values resolve
  against that field's own option list from ``serving.json``.
* **Out-of-range values are surfaced, not corrected.** A number outside the training range
  is returned with ``status="needs_review"`` so a person decides, rather than being clipped.

A fourth applies to photos and scans: **every value read by OCR is marked for checking**,
because a misread character (a 5 for a 6) produces a plausible number that no rule here can
catch. The person compares it with the paper; the extractor does not vouch for it.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from config import MODELS_DIR
from ml.extraction.aliases import ALIASES, BP_COMPONENT, NOT_MEASURED_TEXTS
from ml.extraction.ocr import (
    MAX_OCR_PAGES,
    DocumentError,
    image_lines,
    is_image,
    scanned_pdf_lines,
)

# Vertical tolerance when grouping words into a line, in PDF points.
LINE_TOLERANCE = 2.5

PDF_MAGIC = b"%PDF-"

OCR_NOTE = "Read from a photo or scan. Please check it against your report."

_PUNCT = re.compile(r"[^a-z0-9 ]+")
# Anchored: the value follows the label immediately. An unanchored search would
# pull a number out of the middle of a different question that merely starts with
# this field's name.
_NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?")
_BP_PAIR = re.compile(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$")
_RANGE = re.compile(r"^\s*\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?\s*$")


def _norm(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — for label comparison only."""
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


# Normalised through the same function as the text they are compared against, so entries
# like "n/a" cannot silently fail to match once punctuation is stripped to whitespace.
_NOT_MEASURED = frozenset(_norm(t) for t in NOT_MEASURED_TEXTS) - {""}
# The same phrases with spaces removed, for OCR text ("Notperformed").
_NOT_MEASURED_SQUASHED = frozenset(t.replace(" ", "") for t in _NOT_MEASURED) - {""}


@dataclass
class ExtractedField:
    name: str
    label: str
    unit: str
    value: float | None
    display: str
    raw_text: str
    page: int | None
    status: str          # "found" | "needs_review" | "missing"
    confidence: str      # "high" | "medium" | "low"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExtractionResult:
    disease: str
    module: str
    n_expected: int
    n_found: int
    n_needs_review: int
    n_missing: int
    pages: int
    fields: list[ExtractedField] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    note: str = ""
    # "pdf_text" (read from the PDF's text layer), "pdf_scan" (a PDF of page images, read by
    # OCR) or "image" (a photo or scan uploaded as an image, read by OCR).
    source: str = "pdf_text"

    def values(self) -> dict[str, float | None]:
        """The payload shape ``POST /predict/{disease}`` expects."""
        return {f.name: f.value for f in self.fields}

    def to_dict(self) -> dict:
        return {
            "disease": self.disease,
            "module": self.module,
            "source": self.source,
            "n_expected": self.n_expected,
            "n_found": self.n_found,
            "n_needs_review": self.n_needs_review,
            "n_missing": self.n_missing,
            "pages": self.pages,
            "note": self.note,
            "warnings": self.warnings,
            "fields": [f.to_dict() for f in self.fields],
        }


@lru_cache(maxsize=None)
def _schema(disease: str) -> dict:
    path = MODELS_DIR / disease / "serving.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `python -m scripts.export_serving_assets`."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _label_index(disease: str) -> list[tuple[str, str]]:
    """``(normalised label, field name)`` sorted longest-first.

    Longest-first is what keeps "Red blood cell count" from being captured by the shorter
    "Red blood cells", which is a different field on the same report.
    """
    schema = _schema(disease)
    pairs: set[tuple[str, str]] = set()
    for f in schema["features"]:
        pairs.add((_norm(f["label"]), f["name"]))
        for alias in ALIASES.get(disease, {}).get(f["name"], []):
            pairs.add((_norm(alias), f["name"]))
    return sorted(pairs, key=lambda p: -len(p[0]))


def pdf_lines(data: bytes) -> list[tuple[int, str]]:
    """``(page number, line text)`` for every line of a text-layer PDF.

    Lines are rebuilt from word positions rather than taken from ``extract_text`` so that a
    label and its value are reliably on the same line even in a two-column layout.
    """
    import pdfplumber

    out: list[tuple[int, str]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
            rows: dict[float, list[dict]] = {}
            for w in words:
                key = next(
                    (k for k in rows if abs(k - w["top"]) <= LINE_TOLERANCE), w["top"]
                )
                rows.setdefault(key, []).append(w)
            for top in sorted(rows):
                line = " ".join(w["text"] for w in sorted(rows[top], key=lambda w: w["x0"]))
                if line.strip():
                    out.append((page_no, line.strip()))
    return out


def page_count(data: bytes) -> int:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return len(pdf.pages)


def _match_label(disease: str, line: str) -> tuple[str, str] | None:
    """Find the longest known label this line starts with. Returns ``(field, remainder)``.

    Candidates are tried longest-first, so "Red blood cell count" is not captured by the
    shorter "Red blood cells" — a different field on the same report.
    """
    norm_line = _norm(line)
    for norm_label, name in _label_index(disease):
        rest: str | None = None
        if norm_line == norm_label:
            rest = ""
        elif norm_line.startswith(norm_label + " "):
            # Map back to the original line so the value keeps its casing and formatting.
            words = line.split()
            rest = norm_line[len(norm_label):].strip()
            for take in range(len(words), 0, -1):
                if _norm(" ".join(words[:take])) == norm_label:
                    rest = " ".join(words[take:])
                    break
        if rest is not None:
            return name, rest
    return None


def _strip_unit(text: str, unit: str) -> str:
    """Remove a trailing unit so "9.6 g/dL" parses as 9.6."""
    if not unit:
        return text.strip()
    pattern = re.compile(re.escape(unit) + r"\s*$", re.IGNORECASE)
    return pattern.sub("", text).strip()


def _parse_value(
    disease: str, feature: dict, raw: str, *, ocr: bool = False
) -> tuple[float | None, str, str]:
    """``(value, status, note)`` for one field's raw text, judged against its own schema.

    ``ocr`` additionally lets a coded answer match one of its options with spaces and
    punctuation ignored, because OCR drops both ("Grade12orGED(highschoolgraduate)"). It is
    still an exact match against an option the model was trained on, never a nearest guess.
    """
    text = raw.strip()
    if not text:
        return None, "missing", "No value found next to this label in the document."
    if _norm(text) in _NOT_MEASURED or (ocr and _squash(text) in _NOT_MEASURED_SQUASHED):
        return None, "missing", f"The report records this as '{text}'."

    # Coded field: resolve against its own options, never a free number.
    options = feature.get("options")
    if options:
        for o in options:
            if _norm(str(o["label"])) == _norm(text):
                return float(o["value"]), "found", ""
            if ocr and _squash(str(o["label"])) == _squash(text):
                return float(o["value"]), "found", ""
        number = _NUMBER.match(text.strip())
        if number:
            v = float(number.group())
            if any(o["value"] == v for o in options):
                return v, "found", ""
        allowed = ", ".join(str(o["label"]) for o in options)
        return None, "needs_review", (
            f"'{text}' is not one of the values this model recognises ({allowed})."
        )

    stripped = _strip_unit(text, feature.get("unit", ""))

    # A blood pressure printed as one pair: take the half this specific field was trained on.
    pair = _BP_PAIR.match(stripped)
    if pair:
        component = BP_COMPONENT.get(f"{disease}.{feature['name']}")
        if component:
            v = float(pair.group(1) if component == "systolic" else pair.group(2))
            return v, "found", f"Read the {component} value from '{stripped}'."
        return None, "needs_review", (
            f"'{stripped}' is a blood-pressure pair and this field expects a single number."
        )

    if _RANGE.match(stripped):
        # "75-79" is a band, not a reading. Taking either end would invent a precision the
        # document does not have.
        return None, "needs_review", (
            f"'{stripped}' is a range, and this field expects a single value."
        )

    number = _NUMBER.match(stripped)
    if not number:
        return None, "needs_review", (
            f"Could not read a value from '{text}'. The number must follow the label "
            f"directly."
        )
    v = float(number.group())

    lo, hi = feature.get("observed_min"), feature.get("observed_max")
    if lo is not None and hi is not None and not (lo <= v <= hi):
        return v, "needs_review", (
            f"{v:g} is outside the range this model was trained on ({lo:g}-{hi:g}). "
            "Check the units on the report."
        )
    return v, "found", ""


@dataclass
class DocumentText:
    """The text lines of one document, before any model's fields are looked for in them."""
    source: str                                  # "pdf_text" | "pdf_scan" | "image"
    pages: int
    lines: list[tuple[int, list[str]]]           # (page, segments); one segment for PDF text
    warnings: list[str] = field(default_factory=list)


def read_document(data: bytes) -> DocumentText:
    """Turn uploaded bytes into text lines. Sniffs the bytes; never trusts a filename."""
    if data.startswith(PDF_MAGIC):
        lines = pdf_lines(data)
        pages = page_count(data)
        if lines:
            return DocumentText("pdf_text", pages, [(p, [t]) for p, t in lines])
        ocr, n_read = scanned_pdf_lines(data)
        warnings = []
        if pages > n_read:
            warnings.append(
                f"Only the first {n_read} of {pages} pages were read. Upload the pages "
                "with the results on them if anything is missing."
            )
        return DocumentText("pdf_scan", pages, ocr, warnings)
    if is_image(data):
        return DocumentText("image", 1, image_lines(data))
    raise DocumentError("This file is not a PDF or an image (JPG, PNG or WebP).")


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@lru_cache(maxsize=None)
def _squashed_labels(disease: str) -> list[tuple[str, str]]:
    """``(label without spaces, label)`` longest-first, for restoring OCR'd labels."""
    return [(_squash(norm), norm) for norm, _ in _label_index(disease) if _squash(norm)]


def _respace(disease: str, segments: list[str]) -> str:
    """Join OCR segments into one line, restoring a label whose spaces OCR dropped.

    "Packedcellvolume" + "31 %" becomes "packed cell volume 31 %". A label is only restored
    when it matches the leading segments exactly, ignoring spaces and punctuation, or is a
    prefix of the first segment followed directly by a non-letter ("Haemoglobin9.6g/dL").
    """
    for take in range(len(segments), 0, -1):
        joined = _squash("".join(segments[:take]))
        for squashed, label in _squashed_labels(disease):
            if joined == squashed:
                return " ".join([label, *segments[take:]])
    first = segments[0]
    first_sq = _squash(first)
    for squashed, label in _squashed_labels(disease):
        if first_sq.startswith(squashed) and first_sq != squashed:
            count, cut = 0, None
            for i, ch in enumerate(first):
                if re.match(r"[a-z0-9]", ch.lower()):
                    count += 1
                    if count == len(squashed):
                        cut = i + 1
                        break
            rest = first[cut:] if cut is not None else ""
            if rest and not rest[0].isalpha():
                return " ".join([label, rest.strip(), *segments[1:]]).strip()
    return " ".join(segments)


def extract(disease: str, data: bytes) -> ExtractionResult:
    """Read every field the model needs out of one document. Never invents a value."""
    return extract_from_document(disease, read_document(data))


def extract_from_document(disease: str, doc: DocumentText) -> ExtractionResult:
    """Match one model's fields against already-read text lines."""
    schema = _schema(disease)
    features = {f["name"]: f for f in schema["features"]}
    ocr = doc.source != "pdf_text"
    lines = [
        (page, _respace(disease, segs) if ocr else segs[0]) for page, segs in doc.lines
    ]

    # Ranked so a stronger later match can displace a weaker earlier one. Section headings
    # are the reason: a heading like "RESTING ELECTROCARDIOGRAM" is a legitimate alias for
    # `restecg`, sits above the data row, and carries no value — taking the first match
    # outright would let a heading swallow the field it introduces.
    strength = {"found": 2, "needs_review": 1, "missing": 0}
    hits: dict[str, tuple[float | None, str, str, str, int]] = {}
    for page_no, line in lines:
        matched = _match_label(disease, line)
        if not matched:
            continue
        name, rest = matched
        value, status, note = _parse_value(disease, features[name], rest, ocr=ocr)
        if ocr and value is not None:
            # OCR can misread a digit into another plausible number; a person checks it.
            status, note = "needs_review", f"{note} {OCR_NOTE}".strip()
        if name in hits and strength[status] <= strength[hits[name][1]]:
            continue  # keep the earlier match unless this one is strictly better evidence
        hits[name] = (value, status, note, line, page_no)

    fields: list[ExtractedField] = []
    for name in schema["feature_order"]:
        f = features[name]
        if name in hits:
            value, status, note, line, page_no = hits[name]
            confidence = {"found": "high", "needs_review": "low", "missing": "medium"}[status]
            display = _display(f, value) if value is not None else "—"
            fields.append(ExtractedField(
                name=name, label=f["label"], unit=f.get("unit", ""), value=value,
                display=display, raw_text=line, page=page_no,
                status=status, confidence=confidence, note=note,
            ))
        else:
            fields.append(ExtractedField(
                name=name, label=f["label"], unit=f.get("unit", ""), value=None,
                display="—", raw_text="", page=None, status="missing", confidence="low",
                note="Not found in this document.",
            ))

    n_found = sum(f.status == "found" for f in fields)
    n_review = sum(f.status == "needs_review" for f in fields)
    n_missing = sum(f.status == "missing" for f in fields)

    warnings: list[str] = list(doc.warnings)
    if not lines:
        warnings.append(
            "This PDF has no text layer, and no text could be read from its page images "
            "either. Please enter the values manually."
            if doc.source == "pdf_scan" else
            "No text could be read from this image. Try a sharper, well-lit photo taken "
            "straight on, or enter the values manually."
        )
    elif ocr:
        warnings.append(
            "This report was read from a photo or scan. Every value found is marked for "
            "checking: compare each one with your report."
        )
    if n_missing:
        warnings.append(
            f"{n_missing} of {len(fields)} fields were not found in the document. They are "
            "left blank rather than guessed — complete or mark them on the next screen."
        )
    if n_review:
        warnings.append(
            f"{n_review} value{'s' if n_review != 1 else ''} could not be read confidently "
            "and need checking."
        )

    return ExtractionResult(
        disease=disease,
        module=schema["module"],
        n_expected=len(fields),
        n_found=n_found,
        n_needs_review=n_review,
        n_missing=n_missing,
        pages=doc.pages,
        source=doc.source,
        fields=fields,
        warnings=warnings,
        note=(
            "Text was read from the photo or scan with optical character recognition "
            "(OCR), then matched against this model's own field list. OCR can misread a "
            "character, so every value it found is marked for checking. Nothing was "
            "inferred, completed or guessed: anything not found is left blank for you to "
            "supply."
            if ocr else
            "Values were read directly from the uploaded document by pattern matching "
            "against this model's own field list. Nothing was inferred, completed or "
            "guessed: anything not found is left blank for you to supply."
        ),
    )


def _display(feature: dict, value: float) -> str:
    opts = feature.get("options")
    if opts:
        for o in opts:
            if o["value"] == value:
                return str(o["label"])
    return str(int(value)) if float(value).is_integer() else f"{value:g}"
