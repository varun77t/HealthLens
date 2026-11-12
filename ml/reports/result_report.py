"""The take-away PDF: one analysis, written down.

This is the artifact most likely to outlive the screen that produced it: forwarded, printed,
read months later by someone who never saw the app. So it says on the page, at the top and
again at the foot, that it is an estimate and not a diagnosis, and it lists by name any
detail the estimate did not have.

It is written for the person whose results these are, in the same words as the result
screen. How the estimate is produced (the model, its threshold, its validation) is
documented in the project, not on this page.

Nothing here is computed. Every number is taken from the prediction response the API already
returned, so this document cannot disagree with the screen it came from.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from ml.reports.demo_report import Page

BANNER = "AN ESTIMATE, NOT A MEDICAL DIAGNOSIS"
NOT_A_DIAGNOSIS = (
    "This is an estimate from the details you gave, not a medical diagnosis. If you're "
    "worried about your health, talk to a doctor."
)


NEXT_STEP = {
    "high": "Worth sharing these results with your doctor soon.",
    "moderate": "Worth mentioning to your doctor at your next check-up.",
    "low": "Nothing here stood out strongly. Regular check-ups are still a good idea.",
}


def format_risk(probability: float) -> str:
    """Whole percent, with the extremes as ranges: the same wording as the result screen."""
    pct = probability * 100
    if pct < 1:
        return "under 1%"
    if pct > 99:
        return "over 99%"
    # floor(x + 0.5), not round(): Python rounds halves to even, JavaScript's Math.round
    # rounds them up, and the PDF must show the same number as the screen.
    return f"{math.floor(pct + 0.5)}%"


def _list_of(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _factor_sentence(contribution: float) -> str:
    return "pushed the estimate higher" if contribution >= 0 else "pushed the estimate lower"


def build_result_report(
    prediction: dict,
    out_path: Path,
    *,
    title: str | None = None,
    schema: dict | None = None,
    source_document: str | None = None,
    top_factors: int = 8,
) -> Path:
    """Render one analysis to PDF from a ``/predict`` response. Computes nothing."""
    labels: dict[str, str] = {}
    units: dict[str, str] = {}
    if schema:
        for f in schema.get("features", []):
            labels[f["name"]] = f.get("label", f["name"])
            units[f["name"]] = f.get("unit", "")

    def label_of(name: str) -> str:
        return labels.get(name, name)

    heading = title or prediction["module"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_path), pagesize=A4)
    c.setTitle(heading)
    c.setSubject(BANNER)
    c.setAuthor("HealthLens")

    p = Page(c)
    p.title(heading)
    p.banner(BANNER)
    p.y -= 2 * mm
    p.rule()
    p.kv_line(f"Created: {datetime.now().strftime('%d %b %Y, %H:%M')}", "")
    if source_document:
        p.kv_line(f"From: {source_document}", "")
    p.rule()

    # --- the result -----------------------------------------------------------------
    p.section("Your result")
    band = str(prediction["risk_band"]["label"]).title()
    c.setFont("Helvetica-Bold", 12)
    p._space(8 * mm)
    c.drawString(22 * mm, p.y, f"Estimated risk: {band}")
    p.y -= 7 * mm
    p.row("Estimated risk", format_risk(prediction["probability"]), "")
    p.y -= 1 * mm
    level = str(prediction["risk_band"]["label"]).lower()
    if level in NEXT_STEP:
        p.paragraph(NEXT_STEP[level], size=9)
    p.paragraph(NOT_A_DIAGNOSIS, size=8)

    # --- what stood out ---------------------------------------------------------------
    explanation = prediction.get("explanation")
    if explanation and explanation.get("contributions"):
        p.section("What stood out")
        p.paragraph("The details that moved your estimate the most.", size=8)
        p.y -= 1 * mm
        for con in explanation["contributions"][:top_factors]:
            name = con["feature"]
            value = con.get("value")
            unit = units.get(name, "")
            shown = "not given" if value is None else (
                f"{value:g} {unit}".strip() if unit else f"{value:g}"
            )
            p.row(label_of(name), f"{shown} - {_factor_sentence(con['contribution'])}", "")

    # --- what it did and did not have -------------------------------------------------
    p.section("Details you gave")
    p.row(
        "Details given",
        f"{prediction['n_features_provided']} of {prediction['n_features_expected']}",
        "",
    )
    imputed = prediction.get("imputed_features") or []
    if imputed:
        p.paragraph(
            "Not included: "
            + _list_of([label_of(n).lower() for n in imputed])
            + ". Adding them would give a clearer estimate.",
            size=8,
        )
    extrapolated = prediction.get("extrapolated_features") or []
    if extrapolated:
        p.paragraph(
            "These values look unusual, so please double-check them: "
            + _list_of([label_of(e["feature"]) for e in extrapolated])
            + ".",
            size=8,
        )

    # --- footer ----------------------------------------------------------------------
    p.y -= 2 * mm
    p.rule()
    p.paragraph(f"HealthLens. {NOT_A_DIAGNOSIS}", size=7.5)
    c.showPage()
    c.save()
    return out_path
