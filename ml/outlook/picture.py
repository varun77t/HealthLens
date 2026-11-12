"""Assemble a person's Health Picture from their saved results and health profile.

**Where each value comes from.** A value can be known from a saved check (the heart check's
blood pressure reading, the kidney check's creatinine) or from the health profile the person
filled in. When both exist, the newer one wins, and the response says which was used, so the
screen can show "from your heart check" or "from your profile". Values are only carried
across where the definitions match: the blood sugar check's age band is not an age, and its
"told you have high cholesterol" is not a cholesterol reading, so neither is used for one.

**No imputation.** An equation runs only when every input it needs is known and inside the
range it was built for. Otherwise its card says what is missing or why it does not apply.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime

from ml.outlook import ckdpc, egfr as egfr_mod, prevent
from ml.outlook.headsup import Signals, heads_ups

# Profile field -> what a person sees. Also the order the profile form uses.
PROFILE_FIELDS = {
    "age": "Age",
    "sex": "Sex",
    "systolic_bp": "Blood pressure, top number",
    "total_cholesterol": "Total cholesterol",
    "hdl": "HDL cholesterol",
    "creatinine": "Creatinine",
    "bmi": "BMI",
    "diabetes": "Diagnosed with diabetes",
    "diabetes_medicine": "Diabetes medicine",
    "hba1c": "HbA1c",
    "uacr": "Urine albumin (UACR)",
    "high_bp": "Told you have high blood pressure",
    "bp_medicine": "Blood pressure medicine",
    "statin": "Cholesterol medicine (statin)",
    "heart_disease": "Had heart disease or a stroke",
    "smoking": "Smoking",
    "african_american": "African American",
}

CHECK_NAMES = {"heart": "heart check", "kidney": "kidney check", "diabetes": "blood sugar check"}


@dataclass
class Saved:
    """The newest saved result of one check."""

    id: str
    disease: str
    band: str
    probability: float
    created_at: datetime
    features: dict


@dataclass
class Known:
    value: object
    source: str  # "heart check", "profile", "calculated from creatinine (kidney check)"
    at: datetime | None


def _f(saved: Saved | None, name: str):
    if saved is None:
        return None
    return saved.features.get(name)


def resolve(saved: dict[str, Saved | None], profile: dict, profile_at: datetime | None
            ) -> dict[str, Known]:
    """Every value the rules and equations use, newest source first."""
    h, k, d = saved.get("heart"), saved.get("kidney"), saved.get("diabetes")
    p = profile or {}

    def from_check(s: Saved | None, value):
        return None if s is None or value is None else (value, CHECK_NAMES[s.disease], s.created_at)

    def from_profile(value):
        return None if value is None else (value, "profile", profile_at)

    def yes(v):
        return None if v is None else bool(v)

    def cvd_from_diabetes():
        heart, stroke = _f(d, "HeartDiseaseorAttack"), _f(d, "Stroke")
        if heart is None and stroke is None:
            return None
        return bool(heart) or bool(stroke)

    smoking = p.get("smoking")
    candidates = {
        "age": [from_check(h, _f(h, "age")), from_check(k, _f(k, "age")), from_profile(p.get("age"))],
        "female": [from_check(h, None if _f(h, "sex") is None else _f(h, "sex") == 0),
                   from_check(d, None if _f(d, "Sex") is None else _f(d, "Sex") == 0),
                   from_profile(None if p.get("sex") is None else p["sex"] == "female")],
        "sbp": [from_check(h, _f(h, "trestbps")), from_profile(p.get("systolic_bp"))],
        "total_cholesterol": [from_check(h, _f(h, "chol")), from_profile(p.get("total_cholesterol"))],
        "creatinine": [from_check(k, _f(k, "sc")), from_profile(p.get("creatinine"))],
        "bmi": [from_check(d, _f(d, "BMI")), from_profile(p.get("bmi"))],
        "diabetes": [from_check(k, yes(_f(k, "dm"))), from_profile(p.get("diabetes"))],
        "high_bp": [from_check(k, yes(_f(k, "htn"))), from_check(d, yes(_f(d, "HighBP"))),
                    from_profile(p.get("high_bp"))],
        "heart_disease": [from_check(k, yes(_f(k, "cad"))), from_check(d, cvd_from_diabetes()),
                          from_profile(p.get("heart_disease"))],
        "ever_smoked": [from_check(d, yes(_f(d, "Smoker"))),
                        from_profile(None if smoking is None else smoking in ("former", "current"))],
        # Someone who has never smoked is not smoking now; the reverse is not known.
        "current_smoker": [from_check(d, False if _f(d, "Smoker") == 0 else None),
                           from_profile(None if smoking is None else smoking == "current")],
        "hdl": [from_profile(p.get("hdl"))],
        "bp_medicine": [from_profile(p.get("bp_medicine"))],
        "statin": [from_profile(p.get("statin"))],
        "hba1c": [from_profile(p.get("hba1c"))],
        "uacr": [from_profile(p.get("uacr"))],
        "diabetes_medicine": [from_profile(p.get("diabetes_medicine"))],
        "african_american": [from_profile(p.get("african_american"))],
    }

    known: dict[str, Known] = {}
    for key, options in candidates.items():
        options = [o for o in options if o is not None]
        if options:
            value, source, at = max(options, key=lambda o: o[2] or datetime.min)
            known[key] = Known(value, source, at)

    # eGFR is calculated, never asked for: it needs creatinine, age and sex.
    if all(x in known for x in ("creatinine", "age", "female")) and known["age"].value >= 18:
        cr = known["creatinine"]
        known["egfr"] = Known(
            egfr_mod.ckd_epi_2021(float(cr.value), float(known["age"].value),
                                  bool(known["female"].value)),
            f"calculated from creatinine ({cr.source})",
            cr.at,
        )
    return known


# Equation input -> the profile field a person fills in to supply it.
ASK_FOR = {
    "age": "age", "female": "sex", "sbp": "systolic_bp", "total_cholesterol": "total_cholesterol",
    "hdl": "hdl", "egfr": "creatinine", "diabetes": "diabetes", "current_smoker": "smoking",
    "bp_medicine": "bp_medicine", "statin": "statin", "heart_disease": "heart_disease",
    "african_american": "african_american", "ever_smoked": "smoking", "high_bp": "high_bp",
    "bmi": "bmi", "uacr": "uacr", "hba1c": "hba1c", "diabetes_medicine": "diabetes_medicine",
}

PREVENT_INPUTS = ["age", "female", "sbp", "total_cholesterol", "hdl", "diabetes", "current_smoker",
                  "egfr", "bp_medicine", "statin", "heart_disease"]


# Where an equation input is not literally the profile field (eGFR is worked out from
# creatinine; "female" is the answer to "sex"), the card names the input itself.
INPUT_LABELS = {"egfr": "Kidney function (eGFR)", "female": "Sex", "current_smoker": "Smokes now",
                "ever_smoked": "Ever smoked", "high_bp": "High blood pressure"}


def _used(known: dict[str, Known], keys: list[str]) -> list[dict]:
    return [{"key": k, "label": INPUT_LABELS.get(k, PROFILE_FIELDS[ASK_FOR[k]]),
             "value": known[k].value, "source": known[k].source} for k in keys if k in known]


def _missing(known: dict[str, Known], keys: list[str]) -> list[dict]:
    fields = []
    for k in keys:
        if k not in known and ASK_FOR[k] not in {f["field"] for f in fields}:
            fields.append({"field": ASK_FOR[k], "label": PROFILE_FIELDS[ASK_FOR[k]]})
    return fields


def heart_outlook(known: dict[str, Known]) -> dict:
    card = {
        "organ": "heart",
        "years": 10,
        "measures": "chance of heart disease, including heart failure",
        "equation": prevent.CITATION,
        "url": "https://doi.org/10.1161/CIRCULATIONAHA.123.067626",
    }
    if known.get("heart_disease") and known["heart_disease"].value:
        return {**card, "state": "not_applicable",
                "reason": "This estimate is for people who haven't had heart disease or a stroke."}
    age = known.get("age")
    if age is not None and not 30 <= float(age.value) <= 79:
        return {**card, "state": "not_applicable",
                "reason": "This estimate is for adults aged 30 to 79."}

    missing = _missing(known, PREVENT_INPUTS)
    if missing:
        return {**card, "state": "missing", "missing": missing,
                "inputs": _used(known, PREVENT_INPUTS)}

    x = prevent.PreventInputs(
        age=float(age.value), female=bool(known["female"].value), sbp=float(known["sbp"].value),
        total_cholesterol=float(known["total_cholesterol"].value), hdl=float(known["hdl"].value),
        diabetes=bool(known["diabetes"].value), current_smoker=bool(known["current_smoker"].value),
        egfr=float(known["egfr"].value), bp_medicine=bool(known["bp_medicine"].value),
        statin=bool(known["statin"].value),
    )
    outside = prevent.out_of_range(x)
    if outside:
        names = ", ".join(PROFILE_FIELDS[ASK_FOR[n]] for n in outside)
        return {**card, "state": "not_applicable",
                "reason": f"Some values are outside the range this estimate was built for: {names}.",
                "inputs": _used(known, PREVENT_INPUTS)}
    return {**card, "state": "ready", "probability": prevent.ten_year_total_cvd(x),
            "inputs": _used(known, PREVENT_INPUTS)}


def kidney_outlook(known: dict[str, Known]) -> dict:
    card = {
        "organ": "kidneys",
        "years": 5,
        "measures": "chance your kidney function drops below the healthy range",
        "equation": ckdpc.CITATION,
        "url": "https://doi.org/10.1001/jama.2019.17379",
    }
    below = ("Your kidney function is already below the healthy range, so this estimate (which "
             "predicts a first drop) doesn't apply. Talk to a doctor about your kidneys.")
    e = known.get("egfr")
    if e is not None and e.value < 60:
        return {**card, "state": "not_applicable", "reason": below}
    if not ckdpc.available():
        return {**card, "state": "pending", "reason": "This estimate isn't available yet."}
    age = known.get("age")
    if age is not None and not ckdpc.AGE_RANGE[0] <= float(age.value) <= ckdpc.AGE_RANGE[1]:
        return {**card, "state": "not_applicable",
                "reason": "This estimate is for adults aged 20 to 80."}

    # "Hypertensive" counts a diagnosis or blood pressure medicine; unknown only if both are.
    hyper = None
    if "high_bp" in known or "bp_medicine" in known:
        hyper = bool(known["high_bp"].value if "high_bp" in known else False) or bool(
            known["bp_medicine"].value if "bp_medicine" in known else False)

    needed = ["age", "female", "african_american", "egfr", "heart_disease", "ever_smoked", "bmi",
              "diabetes"]
    missing = _missing(known, needed)
    if hyper is None:
        missing.append({"field": "high_bp", "label": PROFILE_FIELDS["high_bp"]})
    diabetic = bool(known["diabetes"].value) if "diabetes" in known else None
    extra = ["uacr", "hba1c", "diabetes_medicine"] if diabetic else []
    missing += [m for m in _missing(known, extra) if m not in missing]
    used_keys = needed + ["high_bp", "bp_medicine"] + (extra or ["uacr"])
    if missing:
        return {**card, "state": "missing", "missing": missing, "inputs": _used(known, used_keys)}

    cr = float(known["creatinine"].value)
    female, black = bool(known["female"].value), bool(known["african_american"].value)
    egfr_2009 = ckdpc.ckd_epi_2009(cr, float(age.value), female, black)
    if egfr_2009 < 60:  # the equation's own eGFR; keep both gates so the page never contradicts itself
        return {**card, "state": "not_applicable", "reason": below}
    x = ckdpc.CkdpcInputs(
        age=float(age.value), female=female, black=black, egfr=egfr_2009,
        cvd=bool(known["heart_disease"].value), ever_smoked=bool(known["ever_smoked"].value),
        hypertension=hyper, bmi=float(known["bmi"].value), diabetes=bool(diabetic),
        acr=float(known["uacr"].value) if "uacr" in known else None,
        hba1c=float(known["hba1c"].value) if diabetic else None,
        dm_medicine=str(known["diabetes_medicine"].value) if diabetic else None,
    )
    # Show the eGFR the equation actually used (CKD-EPI 2009), not the 2021 value.
    inputs = [
        {**i, "value": egfr_2009, "source": f"{i['source']}, CKD-EPI 2009 as the equation was built"}
        if i["key"] == "egfr" else i
        for i in _used(known, used_keys)
    ]
    return {**card, "state": "ready", "probability": ckdpc.five_year_risk(x), "inputs": inputs}


def build(saved: dict[str, Saved | None], profile: dict, profile_at: datetime | None) -> dict:
    known = resolve(saved, profile, profile_at)
    signals = Signals(
        sugar_band=saved["diabetes"].band if saved.get("diabetes") else None,
        kidney_band=saved["kidney"].band if saved.get("kidney") else None,
        diagnosed_diabetes=bool(known["diabetes"].value) if "diabetes" in known else None,
        high_bp=(bool(known["high_bp"].value) if "high_bp" in known else False)
        or bool(known["bp_medicine"].value if "bp_medicine" in known else False),
        egfr=known["egfr"].value if "egfr" in known else None,
    )
    return {
        "checks": {
            d: None if s is None else {
                "analysis_id": s.id, "band": s.band, "probability": s.probability,
                "saved_at": s.created_at,
            }
            for d, s in ((d, saved.get(d)) for d in ("diabetes", "kidney", "heart"))
        },
        "heads_ups": [asdict(x) for x in heads_ups(signals)],
        "outlook": [kidney_outlook(known), heart_outlook(known)],
        "known": {k: {"value": v.value, "source": v.source} for k, v in known.items()},
    }
