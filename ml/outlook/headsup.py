"""Level 1 heads-ups: fixed rules, and the published facts each one states.

A heads-up is shown when something in a person's own results points at an organ the result
itself did not test: blood sugar and blood pressure point at the kidneys, the kidneys point at
the heart. The rules are deterministic so the same results always give the same heads-ups,
and every sentence shown comes from :data:`FACTS` with its source. Nothing here is a
probability, and nothing says a person "will" develop anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SOURCES = {
    "cdc_ckd_2023": {
        "name": "CDC, Chronic Kidney Disease in the United States, 2023",
        "url": "https://nccd.cdc.gov/ckd/documents/ckd_factsheet_2023.pdf",
    },
    "ada_soc_s11": {
        "name": "American Diabetes Association, Standards of Care in Diabetes, Section 11",
        "url": "https://doi.org/10.2337/dc25-S011",
    },
    "go_nejm_2004": {
        "name": "Go et al., New England Journal of Medicine, 2004",
        "url": "https://doi.org/10.1056/NEJMoa041031",
    },
}

# Each fact is a sentence a person reads, tied to the source that states it.
FACTS = {
    "ckd_diabetes_and_bp": ("About 1 in 3 adults with diabetes, and 1 in 5 with high blood "
                            "pressure, may have kidney disease. Most don't know it.",
                            ["cdc_ckd_2023"]),
    "ckd_diabetes": ("About 1 in 3 adults with diabetes may have kidney disease. Most don't "
                     "know it.", ["cdc_ckd_2023"]),
    "ckd_bp": ("About 1 in 5 adults with high blood pressure may have kidney disease. Most "
               "don't know it.", ["cdc_ckd_2023"]),
    "ckd_heart": ("Kidney disease raises the chance of heart disease and stroke, even at an "
                  "early stage.", ["go_nejm_2004"]),
}

ASK_KIDNEY = "A urine albumin test and an eGFR blood test."
ASK_KIDNEY_DIABETES = (" For people with diabetes, these are recommended at least once a year.",
                       "ada_soc_s11")
ASK_HEART = "Whether your heart should be checked as well."


@dataclass
class Signals:
    """What a person's results say, resolved before the rules run."""

    sugar_band: str | None = None  # blood sugar check: low / moderate / high
    kidney_band: str | None = None
    diagnosed_diabetes: bool | None = None
    high_bp: bool | None = None
    egfr: float | None = None


@dataclass
class HeadsUp:
    organ: str  # "kidneys" | "heart"
    because: list[str]
    fact: str
    ask: str
    sources: list[dict] = field(default_factory=list)


def _sources(keys: list[str]) -> list[dict]:
    seen, out = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(SOURCES[k])
    return out


def heads_ups(s: Signals) -> list[HeadsUp]:
    out: list[HeadsUp] = []

    # Kidneys: blood sugar and blood pressure.
    sugar_reasons = []
    if s.diagnosed_diabetes:
        sugar_reasons.append("You have diabetes")
    elif s.sugar_band == "high":
        sugar_reasons.append("Blood sugar result: High")
    bp_reasons = ["Told you have high blood pressure"] if s.high_bp else []
    if sugar_reasons or bp_reasons:
        key = ("ckd_diabetes_and_bp" if sugar_reasons and bp_reasons
               else "ckd_diabetes" if sugar_reasons else "ckd_bp")
        fact, keys = FACTS[key]
        ask = ASK_KIDNEY
        keys = list(keys)
        if sugar_reasons:
            ask += ASK_KIDNEY_DIABETES[0]
            keys.append(ASK_KIDNEY_DIABETES[1])
        out.append(HeadsUp("kidneys", sugar_reasons + bp_reasons, fact, ask, _sources(keys)))

    # Heart: the kidneys.
    kidney_reasons = []
    if s.kidney_band in ("high", "moderate"):
        kidney_reasons.append(f"Kidney result: {s.kidney_band.capitalize()}")
    if s.egfr is not None and s.egfr < 60:
        kidney_reasons.append(f"Kidney function (eGFR) {round(s.egfr)}, below 60")
    if kidney_reasons:
        fact, keys = FACTS["ckd_heart"]
        out.append(HeadsUp("heart", kidney_reasons, fact, ASK_HEART, _sources(keys)))

    return out
