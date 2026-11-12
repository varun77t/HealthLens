"""Health Picture: published equations, heads-up rules, and the /picture and /profile routes.

The equation tests pin our implementation to values published by the equations' authors, so
a typo in a coefficient file fails here:

* PREVENT: the reference case in the preventr test suite (the paper's worked example): a
  50-year-old with SBP 160 on treatment, total cholesterol 200, HDL 45, diabetes, non-smoker,
  eGFR 90 -> 10-year total CVD 14.7% (female) and 16.3% (male).
* CKD-PC: rows of the JAMA 2019 supplement, eTable 9 (no diabetes) and eTable 10 (diabetes),
  which assume eGFR 90 and, with diabetes, HbA1c 7.4% on oral medicine. During development
  all 1,110 rows of both tables were reproduced to within 0.01 percentage points; a spread of
  them is kept here. Two more cases were checked against the consortium's online calculator
  (ckdpcrisk.org): 32.65% and 30.50%.
"""
from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from ml.outlook import ckdpc, prevent
from ml.outlook.egfr import ckd_epi_2021
from ml.outlook.headsup import Signals, heads_ups
from ml.outlook.picture import Saved, build, resolve
from tests.conftest import register

# --- PREVENT -------------------------------------------------------------------------------

REF = dict(age=50, sbp=160, bp_medicine=True, total_cholesterol=200, hdl=45, statin=False,
           diabetes=True, current_smoker=False, egfr=90, bmi=35)


@pytest.mark.parametrize("female, expected", [(True, 0.147), (False, 0.163)])
def test_prevent_reproduces_the_published_reference_case(female, expected):
    risk = prevent.ten_year_total_cvd(prevent.PreventInputs(female=female, **REF))
    assert round(risk, 3) == expected


def test_prevent_refuses_values_outside_its_range():
    with pytest.raises(ValueError):
        prevent.ten_year_total_cvd(prevent.PreventInputs(female=True, **{**REF, "age": 25}))
    with pytest.raises(ValueError):
        prevent.ten_year_total_cvd(prevent.PreventInputs(female=True, **{**REF, "hdl": 120}))


def test_prevent_moves_the_right_way():
    base = prevent.PreventInputs(female=True, **REF)
    smoker = prevent.PreventInputs(female=True, **{**REF, "current_smoker": True})
    low_egfr = prevent.PreventInputs(female=True, **{**REF, "egfr": 45})
    assert prevent.ten_year_total_cvd(smoker) > prevent.ten_year_total_cvd(base)
    assert prevent.ten_year_total_cvd(low_egfr) > prevent.ten_year_total_cvd(base)


# --- eGFR ----------------------------------------------------------------------------------

def test_ckd_epi_2021_matches_a_hand_calculation():
    # 142 * (1.2/0.7)^-1.2 * 0.9938^62 * 1.012 = 51.2
    assert round(ckd_epi_2021(1.2, 62, female=True), 1) == 51.2
    assert ckd_epi_2021(0.8, 40, female=False) > 100


# --- CKD-PC --------------------------------------------------------------------------------

# (BMI, ever smoked, CVD, hypertension, Black, female, age, ACR or None, published %)
ETABLE_9 = [
    (25, False, False, False, False, False, 25, None, 0.77),
    (25, False, False, False, False, False, 50, 50, 4.04),
    (25, False, False, False, False, False, 75, 500, 18.53),
    (25, False, False, False, False, True, 25, None, 0.93),
    (25, False, False, False, False, True, 25, 50, 1.38),
]
ETABLE_10 = [
    (25, False, False, False, False, False, 25, 5, 4.59),
    (25, False, False, False, False, False, 25, 50, 6.60),
    (25, False, False, False, False, False, 75, 500, 31.84),
    (25, False, False, False, False, True, 75, 500, 35.61),
    (25, False, False, False, True, False, 25, 5, 5.02),
    (25, False, False, False, True, False, 50, 5, 9.63),
]


def _ckdpc(row, diabetes):
    bmi, smk, cvd, htn, black, female, age, acr, _ = row
    return ckdpc.CkdpcInputs(
        age=age, female=female, black=black, egfr=90, cvd=cvd, ever_smoked=smk,
        hypertension=htn, bmi=bmi, diabetes=diabetes, acr=acr,
        hba1c=7.4 if diabetes else None, dm_medicine="oral" if diabetes else None)


@pytest.mark.parametrize("row", ETABLE_9)
def test_ckdpc_reproduces_etable_9(row):
    assert round(ckdpc.five_year_risk(_ckdpc(row, False)) * 100, 2) == pytest.approx(row[-1], abs=0.011)


@pytest.mark.parametrize("row", ETABLE_10)
def test_ckdpc_reproduces_etable_10(row):
    assert round(ckdpc.five_year_risk(_ckdpc(row, True)) * 100, 2) == pytest.approx(row[-1], abs=0.011)


def test_ckdpc_matches_the_consortium_calculator():
    nondiabetic = ckdpc.CkdpcInputs(age=60, female=False, black=False, egfr=75, cvd=False,
                                    ever_smoked=True, hypertension=True, bmi=30, diabetes=False,
                                    acr=30)
    diabetic = ckdpc.CkdpcInputs(age=55, female=True, black=True, egfr=95, cvd=True,
                                 ever_smoked=False, hypertension=True, bmi=27, diabetes=True,
                                 acr=50, hba1c=8.5, dm_medicine="insulin")
    assert ckdpc.five_year_risk(nondiabetic) * 100 == pytest.approx(32.647481, abs=1e-4)
    assert ckdpc.five_year_risk(diabetic) * 100 == pytest.approx(30.499193, abs=1e-4)


def test_ckdpc_does_not_apply_below_egfr_60_and_needs_acr_with_diabetes():
    x = _ckdpc(ETABLE_10[0], True)
    with pytest.raises(ValueError):
        ckdpc.five_year_risk(ckdpc.CkdpcInputs(**{**x.__dict__, "egfr": 55}))
    with pytest.raises(ValueError):
        ckdpc.five_year_risk(ckdpc.CkdpcInputs(**{**x.__dict__, "acr": None}))


# --- Level 1 rules -------------------------------------------------------------------------

def test_no_heads_up_without_a_reason():
    assert heads_ups(Signals(sugar_band="low", kidney_band="low", high_bp=False)) == []


def test_high_sugar_and_high_bp_point_at_the_kidneys_with_sources():
    [h] = heads_ups(Signals(sugar_band="high", high_bp=True))
    assert h.organ == "kidneys"
    assert h.because == ["Blood sugar result: High", "Told you have high blood pressure"]
    assert "1 in 3" in h.fact and "1 in 5" in h.fact
    assert "at least once a year" in h.ask
    assert {s["name"].split(",")[0] for s in h.sources} == {"CDC", "American Diabetes Association"}


def test_kidneys_point_at_the_heart():
    hs = heads_ups(Signals(kidney_band="moderate", egfr=52))
    assert [h.organ for h in hs] == ["heart"]
    assert "eGFR) 52" in hs[0].because[1]


def test_heads_up_wording_never_predicts_or_diagnoses():
    hs = heads_ups(Signals(sugar_band="high", diagnosed_diabetes=True, high_bp=True,
                           kidney_band="high", egfr=40))
    text = " ".join(h.fact + h.ask + " ".join(h.because) for h in hs).lower()
    for banned in ("will develop", "you have kidney disease", "diagnos", "%"):
        assert banned not in text


# --- assembling the picture ----------------------------------------------------------------

T0, T1 = datetime(2026, 1, 1), datetime(2026, 6, 1)


def _saved(disease, features, band="low", at=T0):
    return Saved(id=disease, disease=disease, band=band, probability=0.1, created_at=at,
                 features=features)


def test_the_newer_value_wins_and_says_where_it_came_from():
    saved = {"heart": _saved("heart", {"age": 50, "trestbps": 150}, at=T0)}
    known = resolve(saved, {"systolic_bp": 128}, T1)
    assert known["sbp"].value == 128 and known["sbp"].source == "profile"
    known = resolve(saved, {"systolic_bp": 128}, datetime(2025, 1, 1))
    assert known["sbp"].value == 150 and known["sbp"].source == "heart check"


def test_the_blood_sugar_age_band_is_never_used_as_an_age():
    known = resolve({"diabetes": _saved("diabetes", {"Age": 9, "Sex": 0})}, {}, None)
    assert "age" not in known and known["female"].value is True


def test_heart_card_lists_what_is_missing_and_runs_once_complete():
    saved = {"heart": _saved("heart", {"age": 50, "sex": 0, "trestbps": 160, "chol": 200}),
             "kidney": _saved("kidney", {"age": 50, "sc": 0.75, "dm": 1, "htn": 1, "cad": 0})}
    card = build(saved, {}, None)["outlook"][1]
    assert card["state"] == "missing"
    assert {m["field"] for m in card["missing"]} == {"hdl", "smoking", "bp_medicine", "statin"}

    profile = {"hdl": 45, "smoking": "never", "bp_medicine": True, "statin": False}
    card = build(saved, profile, T1)["outlook"][1]
    assert card["state"] == "ready"
    assert 0 < card["probability"] < 1
    assert all("source" in i for i in card["inputs"])


def test_heart_card_does_not_apply_after_heart_disease():
    saved = {"kidney": _saved("kidney", {"cad": 1})}
    card = build(saved, {}, None)["outlook"][1]
    assert card["state"] == "not_applicable"


def test_kidney_card_does_not_apply_when_egfr_is_already_below_60():
    saved = {"kidney": _saved("kidney", {"age": 62, "sc": 1.2}),
             "heart": _saved("heart", {"sex": 0})}
    out = build(saved, {}, None)
    assert out["outlook"][0]["state"] == "not_applicable"
    assert any(h["organ"] == "heart" for h in out["heads_ups"])  # eGFR 51 points at the heart


def test_kidney_card_runs_with_diabetes_values():
    saved = {"kidney": _saved("kidney", {"age": 55, "sc": 0.8, "dm": 1, "htn": 1, "cad": 0}),
             "diabetes": _saved("diabetes", {"BMI": 31, "Sex": 1, "Smoker": 0})}
    card = build(saved, {}, None)["outlook"][0]
    assert card["state"] == "missing"
    assert {m["field"] for m in card["missing"]} == {"african_american", "uacr", "hba1c",
                                                     "diabetes_medicine"}
    card = build(saved, {"african_american": False, "uacr": 40, "hba1c": 8.1,
                         "diabetes_medicine": "oral"}, T1)["outlook"][0]
    assert card["state"] == "ready" and 0 < card["probability"] < 1
    # The card lists the eGFR the equation used: CKD-EPI 2009, not the 2021 value.
    [egfr] = [i for i in card["inputs"] if i["key"] == "egfr"]
    assert "2009" in egfr["source"]
    assert egfr["value"] == pytest.approx(ckdpc.ckd_epi_2009(0.8, 55, female=False, black=False))


def test_someone_who_never_smoked_is_not_asked_whether_they_smoke_now():
    known = resolve({"diabetes": _saved("diabetes", {"Smoker": 0})}, {}, None)
    assert known["current_smoker"].value is False
    known = resolve({"diabetes": _saved("diabetes", {"Smoker": 1})}, {}, None)
    assert "current_smoker" not in known  # smoked at some point: "now" is still unknown


# --- routes --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def picture_client():
    with TestClient(app) as c:
        register(c)
        yield c


def test_an_empty_picture_says_nothing_it_cannot_back(picture_client):
    r = picture_client.get("/picture")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["checks"] == {"diabetes": None, "kidney": None, "heart": None}
    assert body["heads_ups"] == []
    assert {c["state"] for c in body["outlook"]} == {"missing"}
    assert "probability" not in str(body["outlook"])


def test_profile_round_trip_and_clearing_a_field(picture_client):
    r = picture_client.patch("/profile", json={"hdl": 52, "smoking": "former", "statin": True})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["hdl"] == 52
    r = picture_client.patch("/profile", json={"hdl": None})
    vals = r.json()["values"]
    assert vals["hdl"] is None and vals["smoking"] == "former" and vals["statin"] is True


def test_profile_rejects_unknown_fields_and_implausible_values(picture_client):
    assert picture_client.patch("/profile", json={"cholesterol": 200}).status_code == 422
    assert picture_client.patch("/profile", json={"hdl": 900}).status_code == 422
    assert picture_client.patch("/profile", json={"smoking": "sometimes"}).status_code == 422


def test_saved_results_feed_the_picture(picture_client):
    features = {"age": 58, "sex": 0, "trestbps": 150, "chol": 240, "cp": 4, "thalach": 140,
                "exang": 1, "oldpeak": 1.5, "slope": 2, "ca": 1, "thal": 7, "fbs": 0,
                "restecg": 0}
    r = picture_client.post("/analyses", json={"disease": "heart", "features": features})
    assert r.status_code == 201, r.text
    body = picture_client.get("/picture").json()
    assert body["checks"]["heart"]["analysis_id"] == r.json()["id"]
    assert body["known"]["sbp"] == {"value": 150, "source": "heart check"}
    known = picture_client.get("/profile").json()["known_from_checks"]
    assert known["total_cholesterol"]["value"] == 240


def test_another_user_never_sees_my_profile(picture_client):
    with TestClient(app) as other:
        register(other)
        assert other.get("/profile").json()["values"]["smoking"] is None
