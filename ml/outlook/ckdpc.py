"""CKD Prognosis Consortium: 5-year risk of incident CKD (eGFR falling below 60).

Nelson RG, Grams ME, Ballew SH, et al. Development of Risk Prediction Equations for Incident
Chronic Kidney Disease. JAMA. 2019;322(21):2104-2114. doi:10.1001/jama.2019.17379.

Two equations, for people without and with diabetes (supplement eTable 8):

    risk = 1 - exp(-(5 ** shape) * exp(LP))

    LP terms        age/5 - 11; female; Black; 15 - min(eGFR, 90)/5; max(0, eGFR - 90)/5;
                    history of CVD; ever smoked; hypertension; BMI/5 - 5.4
    without DM      + log10(ACR) - expected log10(ACR) (eTable 2); 0 when ACR is not known
    with DM         + (HbA1c - 7), insulin, no DM medicine, their interactions; log10(ACR) - 1
                    (ACR is required)

eGFR here is CKD-EPI **2009**, with its race coefficient, because that is the eGFR the
equations were fitted on (supplement eAppendix 1.1). It is not the 2021 eGFR shown elsewhere
on the page; feeding a different eGFR into a fitted equation would change its answer.

Applies to adults aged 20-80 (the consortium's own calculator range) with eGFR above 60. The
implementation reproduces the paper's worked tables (eTables 9-10) exactly; see
``tests/test_outlook.py``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data" / "ckdpc_incident_ckd.json"
CITATION = "CKD Prognosis Consortium equation (Nelson et al., JAMA 2019)"
AGE_RANGE = (20, 80)


@lru_cache(maxsize=1)
def coefficients() -> dict | None:
    return json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else None


def available() -> bool:
    return coefficients() is not None


def ckd_epi_2009(creatinine_mg_dl: float, age: float, female: bool, black: bool) -> float:
    """CKD-EPI 2009 eGFR, exactly as stated in the supplement (eAppendix 1.1)."""
    k = 0.7 if female else 0.9
    a = -0.329 if female else -0.411
    ratio = creatinine_mg_dl / k
    egfr = 141 * min(ratio, 1.0) ** a * max(ratio, 1.0) ** -1.209 * 0.993**age
    if female:
        egfr *= 1.018
    if black:
        egfr *= 1.159
    return egfr


@dataclass(frozen=True)
class CkdpcInputs:
    age: float
    female: bool
    black: bool
    egfr: float  # CKD-EPI 2009
    cvd: bool
    ever_smoked: bool
    hypertension: bool
    bmi: float
    diabetes: bool
    acr: float | None = None  # mg/g; required with diabetes
    hba1c: float | None = None  # %; required with diabetes
    dm_medicine: str | None = None  # "none" | "oral" | "insulin"; required with diabetes


def _shared(c: dict, x: CkdpcInputs) -> float:
    return (c["age"] * (x.age / 5 - 11) + c["female"] * x.female + c["black"] * x.black
            + c["egfr_below_90"] * (15 - min(x.egfr, 90) / 5)
            + c["egfr_above_90"] * max(0.0, x.egfr - 90) / 5
            + c["cvd"] * x.cvd + c["ever_smoked"] * x.ever_smoked
            + c["hypertension"] * x.hypertension + c["bmi"] * (x.bmi / 5 - 5.4))


def five_year_risk(x: CkdpcInputs) -> float:
    """5-year probability that eGFR falls below 60."""
    coefs = coefficients()
    if coefs is None:
        raise RuntimeError("CKD-PC coefficients are not available")
    if not AGE_RANGE[0] <= x.age <= AGE_RANGE[1]:
        raise ValueError("outside the CKD-PC age range")
    if x.egfr < 60:
        raise ValueError("CKD-PC predicts a first drop below eGFR 60; eGFR is already below it")

    if not x.diabetes:
        c = coefs["nondiabetic"]
        lp = c["intercept"] + _shared(c, x)
        if x.acr is not None:
            e = coefs["expected_log10_acr_nondiabetic"]
            expected = e["intercept"] + _shared(e, x)
            lp += c["log10_acr_vs_expected"] * (math.log10(x.acr) - expected)
    else:
        if x.acr is None or x.hba1c is None or x.dm_medicine not in ("none", "oral", "insulin"):
            raise ValueError("the diabetes equation needs ACR, HbA1c and diabetes medicine")
        c = coefs["diabetic"]
        h = x.hba1c - 7
        insulin = float(x.dm_medicine == "insulin")
        no_med = float(x.dm_medicine == "none")
        lp = (c["intercept"] + _shared(c, x) + c["hba1c"] * h + c["insulin"] * insulin
              + c["no_dm_medicine"] * no_med + c["hba1c_x_insulin"] * h * insulin
              + c["hba1c_x_no_dm_medicine"] * h * no_med
              + c["log10_acr_minus_1"] * (math.log10(x.acr) - 1))
    return 1.0 - math.exp(-(5 ** c["shape"]) * math.exp(lp))
