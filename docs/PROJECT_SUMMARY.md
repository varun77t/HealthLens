# HealthLens: Project Summary

*Multi-disease explainable risk estimation: heart disease, chronic kidney disease, diabetes.
Research and education tool, not a medical diagnosis.*

## 1. What it is
A web app where a signed-in user uploads a lab report (a PDF, a scanned PDF or a phone photo) or types values, confirms the
values the app read, and receives a calibrated risk estimate with a plain-language SHAP
explanation and a downloadable PDF. Three independent pipelines, never combined into an
"overall health score".

## 2. Current state
| | Heart | Kidney | Diabetes |
|---|---|---|---|
| Data | UCI Cleveland (id 45), 303 rows | UCI CKD (id 336), 400 rows | CDC BRFSS 2015 (id 891), 253,680 rows |
| Model | XGBoost + Platt | SVM, raw probabilities | XGBoost + isotonic |
| Threshold (Youden's J, train only) | 0.644 | 0.579 | 0.139 |
| Test ROC-AUC | 0.953 | 0.999 | 0.832 |
| Explainer | TreeSHAP | KernelSHAP | TreeSHAP |
| Features | 13 | 24 | 21 |

- **Backend:** FastAPI, SQLAlchemy + Alembic (SQLite or Postgres). Models load once at start-up;
  nothing trains while serving. Routes: auth, models, predict, scenario, analytics, documents
  (extract / demo reports / PDF report), analyses (saved history).
- **Frontend:** React 18 + Vite + Tailwind, TypeScript, light/dark theme, GSAP landing animation.
  Flow: sign in, choose assessment, upload or enter values, review, result, history.
- **Security:** mandatory auth; httpOnly session cookie with a SHA-256-hashed opaque token;
  argon2id passwords; rate limits stored in the database; every non-public route returns 401
  without a session (swept by a test); uploaded files are never stored or logged; production mode
  refuses to start with insecure settings.
- **Tests:** 387 passing at the last recorded run (`docs/AUTH.md`).
- **Docs:** `docs/` (API, AUTH, FRONTEND, PROJECT_STATUS, PROJECT_GUIDE), `reports/<disease>/`
  (EDA, selection, metrics, calibration, fairness, figures), model cards in `models/<disease>/`.

## 3. Work done in this working session
- **Final-review preparation:** a 9-slide presentation in the college template (title, abstract,
  literature gap, architecture, methodology, results, application, conclusion, references),
  later rebuilt as a 16:9 `.pptx` in Downloads.
- **UI polish:** Geist bold navbar; upload area that contrasts in both themes; dark "High" result
  card with a dot for the flagged state; landing page restyled (animated DNA-helix canvas,
  dark mode kept).
- **Documentation:** README architecture diagram and assessment-flow diagram; README
  screenshots (`docs/screenshots/`); a trained-model results PDF for the teacher; Swagger UI
  and ReDoc enabled for API documentation (`/docs`, `/redoc`, `/openapi.json`).
- **Verification:** frontend (port 5173) and backend (port 8000) confirmed running; `/health`
  reports all three models loaded with their calibration and thresholds.
- **Version control:** several commits pushed to `main` (`git push origin master:main`).
- **New feature, photo and scan upload (OCR):** reports can now be uploaded as a phone photo or
  a scanned PDF. RapidOCR runs locally (no cloud service); tilt is corrected before lines are
  rebuilt; the same schema-bound matcher reads the values; every value read this way is marked
  "Please verify". Measured on the 12 synthetic demo reports as images: 228/228 values correct
  from clean renders, 225/228 from blurred and tilted copies, none wrong. A "Take a photo"
  button appears on phones. 16 new tests (`tests/test_extraction_ocr.py`) plus API tests.
- **Course admin:** project title, abstract and SDG goals (3, 4, 10) entered for the team in
  the class sheet.

## 4. Known limitations (from the docs)
- No external validation for any module: the only candidate heart cohort (Statlog) duplicates
  Cleveland. All figures come from one held-out split of one dataset.
- Small test sets: heart n = 61, kidney n = 80.
- Kidney missingness is informative (a missingness-only model reaches ROC-AUC 0.80).
- Diabetes target is self-reported (BRFSS), so the score is an association, not a diagnosis.
- Subgroup analysis covers sex and age only; kidney has no sex variable.
- No encryption at rest (left to the deployment).

## 5. Not built / deferred
- Paste-report-text input.
- CNN / Grad-CAM imaging module (no code; "coming soon").
- Scenario endpoint exists but has no UI.
- Combined view across the three checks ("My Health Picture"): designed, on hold pending the
  team's decision.

## 6. Run it
- Backend: `.venv/Scripts/python.exe -m uvicorn backend.main:app --port 8000 --reload`
- Frontend: `npm run dev --prefix frontend` (proxies `/api` to port 8000)
- Tests: `pytest`, one foreground run.

## 7. Rules the project holds itself to
Every response carries the research/education disclaimer; no invented numbers (a test re-scores
the test split against `metrics.json`); no choices made on the test set; extraction is
deterministic and never guesses a value; the three diseases are never aggregated; no secrets
in the repository.
