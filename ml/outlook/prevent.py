"""AHA PREVENT, base model: 10-year risk of total cardiovascular disease.

"Total CVD" is atherosclerotic disease (heart attack, stroke) plus heart failure. The base model
is used: it needs no zip code (social deprivation index) and no HbA1c or urine albumin, which
keeps the inputs to values a person can reasonably have.

The equation is a logistic model, with predictors centred and scaled exactly as in the paper
and the preventr reference implementation:

    age            (age - 55) / 10
    non_hdl_c      (total - HDL in mmol/L) - 3.5
    hdl_c          (HDL in mmol/L - 1.3) / 0.3
    sbp_lt_110     (min(SBP, 110) - 110) / 20
    sbp_gte_110    (max(SBP, 110) - 130) / 20
    bmi_lt_30      (min(BMI, 30) - 25) / 5          (zero coefficient for total CVD)
    bmi_gte_30     (max(BMI, 30) - 30) / 5          (zero coefficient for total CVD)
    egfr_lt_60     (min(eGFR, 60) - 60) / -15
    egfr_gte_60    (max(eGFR, 60) - 90) / -15
    plus diabetes, current smoking, BP medicine, statin, and their listed interactions.

Coefficients: ``data/prevent_base_10yr_total_cvd.json`` (provenance inside the file).
Valid ranges are the paper's (also enforced by preventr): age 30-79, SBP 90-180 mm Hg,
total cholesterol 130-320 mg/dL, HDL 20-100 mg/dL, eGFR 15-140. Outside them the equation
is not run. People with known cardiovascular disease are excluded: it is a primary-prevention
tool.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data" / "prevent_base_10yr_total_cvd.json"
MG_DL_TO_MMOL_L = 0.02586  # cholesterol, as in the paper and preventr

CITATION = "AHA PREVENT equations (Khan et al., Circulation 2024)"

RANGES = {
    "age": (30, 79),
    "sbp": (90, 180),
    "total_cholesterol": (130, 320),
    "hdl": (20, 100),
    "egfr": (15, 140),
}


@lru_cache(maxsize=1)
def coefficients() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class PreventInputs:
    age: float
    female: bool
    sbp: float
    total_cholesterol: float  # mg/dL
    hdl: float  # mg/dL
    diabetes: bool
    current_smoker: bool
    egfr: float
    bp_medicine: bool
    statin: bool
    bmi: float | None = None  # not used by total CVD (zero coefficients), accepted for completeness


def out_of_range(x: PreventInputs) -> list[str]:
    """Names of inputs outside the range the equation was built for."""
    bad = []
    for name, (lo, hi) in RANGES.items():
        v = getattr(x, name)
        if not lo <= v <= hi:
            bad.append(name)
    return bad


def terms(x: PreventInputs) -> dict[str, float]:
    age = (x.age - 55) / 10
    non_hdl = (x.total_cholesterol - x.hdl) * MG_DL_TO_MMOL_L - 3.5
    hdl = (x.hdl * MG_DL_TO_MMOL_L - 1.3) / 0.3
    sbp_gte = (max(x.sbp, 110) - 130) / 20
    bmi = x.bmi if x.bmi is not None else 25.0  # value is irrelevant: coefficients are zero
    bmi_gte = (max(bmi, 30) - 30) / 5
    egfr_lt = (min(x.egfr, 60) - 60) / -15
    dm, smoking = float(x.diabetes), float(x.current_smoker)
    bp_tx, statin = float(x.bp_medicine), float(x.statin)
    return {
        "age": age,
        "non_hdl_c": non_hdl,
        "hdl_c": hdl,
        "sbp_lt_110": (min(x.sbp, 110) - 110) / 20,
        "sbp_gte_110": sbp_gte,
        "dm": dm,
        "smoking": smoking,
        "bmi_lt_30": (min(bmi, 30) - 25) / 5,
        "bmi_gte_30": bmi_gte,
        "egfr_lt_60": egfr_lt,
        "egfr_gte_60": (max(x.egfr, 60) - 90) / -15,
        "bp_tx": bp_tx,
        "statin": statin,
        "bp_tx_sbp_gte_110": bp_tx * sbp_gte,
        "statin_non_hdl_c": statin * non_hdl,
        "age_non_hdl_c": age * non_hdl,
        "age_hdl_c": age * hdl,
        "age_sbp_gte_110": age * sbp_gte,
        "age_dm": age * dm,
        "age_smoking": age * smoking,
        "age_bmi_gte_30": age * bmi_gte,
        "age_egfr_lt_60": age * egfr_lt,
        "constant": 1.0,
    }


def ten_year_total_cvd(x: PreventInputs) -> float:
    """10-year probability of total CVD. Raises ``ValueError`` outside the valid ranges."""
    bad = out_of_range(x)
    if bad:
        raise ValueError(f"outside the PREVENT range: {', '.join(bad)}")
    sex = "female" if x.female else "male"
    coefs = coefficients()["terms"]
    t = terms(x)
    if set(t) != set(coefs):  # a data file that does not match the code must not be scored
        raise RuntimeError("PREVENT coefficient terms do not match the implementation")
    log_odds = sum(coefs[name][sex] * value for name, value in t.items())
    return 1.0 / (1.0 + math.exp(-log_odds))
