"""Estimated kidney function (eGFR) from serum creatinine.

CKD-EPI 2021 creatinine equation, without a race term:

    eGFR = 142 * min(Scr/k, 1)^a * max(Scr/k, 1)^-1.200 * 0.9938^age * (1.012 if female)

with k = 0.7 (female) / 0.9 (male) and a = -0.241 (female) / -0.302 (male), Scr in mg/dL.

Inker LA, Eneanya ND, Coresh J, et al. New Creatinine- and Cystatin C-Based Equations to
Estimate GFR without Race. N Engl J Med. 2021;385(19):1737-1749. doi:10.1056/NEJMoa2102953.
The same constants are used by the AHA PREVENT reference implementation (preventr).
"""
from __future__ import annotations

CITATION = "CKD-EPI 2021 creatinine equation (Inker et al., N Engl J Med 2021)"


def ckd_epi_2021(creatinine_mg_dl: float, age: float, female: bool) -> float:
    """eGFR in mL/min/1.73 m², unrounded."""
    if creatinine_mg_dl <= 0:
        raise ValueError("creatinine must be positive")
    if age < 18:
        raise ValueError("CKD-EPI 2021 is for adults")
    k = 0.7 if female else 0.9
    a = -0.241 if female else -0.302
    ratio = creatinine_mg_dl / k
    egfr = 142 * min(ratio, 1.0) ** a * max(ratio, 1.0) ** -1.200 * 0.9938**age
    return egfr * 1.012 if female else egfr
