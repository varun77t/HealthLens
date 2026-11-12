# HealthLens: Project Guide

**Calibrated and explainable risk estimation for heart disease, chronic kidney disease and diabetes**

Dept. of Computer Science and Engineering, Dayananda Sagar College of Engineering, Bengaluru.
Guide: Dr. Annapoorna B R. Team: Varun Hombalamath, Trupthi A Naik, Taneesha M.

This guide explains the whole project, following the three evaluation criteria:

| Part | Criterion | Marks |
|---|---|---|
| [A](#part-a--project-objective--problem-definition) | Project objective and problem definition | 20 |
| [B](#part-b--understanding-of-the-problem-literature-review--existing-system) | Understanding of the problem, literature review and existing system | 25 |
| [C](#part-c--implementation--technical-understanding) | Implementation and technical understanding | 25 |
| [D](#part-d--viva-questions-and-answers) | Likely viva questions, with answers | — |

Every number in this guide comes from the project's own training runs (`reports/`, `models/`)
or from the research paper, where each literature figure is quoted from its cited source.
Read [the one-minute pitch](#the-one-minute-pitch) first.

---

## The one-minute pitch

> Machine-learning papers on disease prediction usually report one number, accuracy, at a
> threshold of 0.5, on one split of a small public dataset. That is not enough to trust a
> model. **HealthLens** builds three separate risk models, for heart disease, chronic kidney
> disease (CKD) and diabetes, each on its own public dataset, under one strict protocol: split
> the data first, make every choice on training data only, and score the test set once. We
> then report what is usually skipped: whether the probabilities are **calibrated**, what
> happens at a **properly chosen threshold**, how the model does in **subgroups** (age and sex),
> and whether an **external validation** set is really independent. Every prediction comes
> with a **SHAP explanation**. The models are served by a **FastAPI** back end to a **React**
> web app, where a user uploads a report or types in values, checks what was read, and gets
> the calibrated estimate with the reasons behind it. It is a research and education tool,
> not a diagnosis.

**Headline results (held-out test set):**

| Disease | Model | Test ROC-AUC | Key finding |
|---|---|---|---|
| Heart | XGBoost + Platt calibration | **0.953** | margin over runner-up only 0.0005 |
| Kidney (CKD) | SVM (RBF), uncalibrated | **0.999** | missingness alone predicts CKD at 0.802 |
| Diabetes | XGBoost + isotonic calibration | **0.832** | threshold raises sensitivity from 14.6% to 79.8% |

---

# Part A — Project objective & problem definition

## A1. What the project is

HealthLens is a web application backed by three independent machine-learning pipelines. Each
pipeline estimates the risk of one condition from one kind of data:

| Module | Estimates | Input data |
|---|---|---|
| Heart Disease Presence | whether angiography would show heart disease | 13 clinical and exercise-test values |
| Chronic Kidney Disease Presence | whether the patient has CKD | 24 lab and history values |
| Diabetes Health-Indicator Risk | whether the person reports prediabetes or diabetes | 21 survey answers |

The user signs in, chooses one assessment, uploads a PDF report (or enters values by hand),
reviews the values that were read, and gets:

1. a **calibrated probability**, meaning a number that behaves like a real frequency;
2. a **decision** at the model's own threshold, not at 0.5;
3. a **risk band** (low / moderate / high) anchored on that threshold;
4. a **SHAP explanation**: which values pushed the estimate up or down;
5. an optional **PDF report**, and an optional **saved history** entry.

(The code project is named *Multi-Disease AI*; HealthLens is the name of the web app.)

## A2. Problem definition

**Problem statement.** Published machine-learning models for heart disease, CKD and diabetes
report high accuracy on public datasets, but they rarely report the evidence needed to decide
whether an estimate can be trusted and acted upon. The project builds and serves risk models
whose **reliability is measured and reported**, not only their accuracy.

Four gaps recur in existing work (explained fully in Part B):

| # | Gap | Why it matters |
|---|---|---|
| 1 | **Calibration is not checked** | A model can rank patients well but still say "70%" when the true rate is 30%. |
| 2 | **Threshold fixed at 0.5** | With imbalanced data, 0.5 can hide most of the cases a model could catch. For our diabetes model, 0.5 finds only 14.6% of positive cases. |
| 3 | **No subgroup results** | A good average can hide poor performance for one age group or sex. |
| 4 | **Weak external validation** | "External" data is often not checked for independence. Ours turned out to be a copy of the training data. |

There are also two quieter problems:

- **Data leakage.** Preprocessing or oversampling done before splitting inflates results.
- **Explanations misread as causes.** SHAP shows what the model relies on, not what causes
  disease.

## A3. Objectives

1. Build **three independent pipelines**, one per disease, each with its own dataset,
   preprocessing, model, threshold and model card. Never combine them into one "health score".
2. Use one **leakage-controlled protocol**: split first, fit all preprocessing inside the
   pipeline, and make every choice (model family, hyper-parameters, calibration, threshold) on
   cross-validated training data. Score the test set **once**.
3. **Compare five model families** fairly, and report honestly when the winner is not
   decisively better.
4. **Calibrate** the probabilities and measure calibration (Brier score, ECE).
5. Choose an **operating threshold** from training data (Youden's J) instead of assuming 0.5.
6. Report **subgroup performance** by age and sex, with 95% confidence intervals and a rule for
   when a subgroup is large enough to report.
7. **Test the external validation set for overlap** before using it.
8. Give every prediction a **SHAP explanation** in plain language.
9. Deliver it as a **secure web application**: sign-in required, PDF upload that never
   invents values, and health data saved only when the user chooses.

## A4. Scope and what it is *not*

- **In scope:** tabular data (numbers and categories from lab reports and surveys), binary risk
  estimation, explanation, a web interface, and user accounts.
- **Not a diagnostic tool.** Every screen, response and PDF carries the disclaimer: *for research
  and educational purposes only; not a medical diagnosis or medical advice.*
- **No combined score.** The three models predict different things, on different populations,
  so a combined number would have no meaning.
- **No training while the app runs.** Models are trained offline; the API only loads them and
  scores.

## A5. Intended users

- **Students and researchers** learning how clinical prediction models should be built and
  reported.
- **Evaluators and reviewers**, who can see every metric, model card and figure.
- **Demonstration users**, who can try the app with the 12 synthetic sample reports in
  `demo_reports/` (2 positive and 2 negative per disease). Each is built from a held-out test
  record.

## A6. Outcomes delivered

| Deliverable | Where |
|---|---|
| Three trained, calibrated, explained models | `models/heart`, `models/kidney`, `models/diabetes` |
| Reports: EDA, model comparison, calibration, fairness, SHAP | `reports/<disease>/` |
| A model card for each model | `models/<disease>/MODEL_CARD.md` |
| FastAPI back end | `backend/` |
| React web application | `frontend/` |
| 8 walkthrough notebooks | `notebooks/` |
| 387 automated tests | `tests/` |
| IEEE-format research paper, 7 pages | `docs/paper/results/` |

---

# Part B — Understanding of the problem, literature review & existing system

## B1. Domain background

**Heart disease (coronary artery disease).** Coronary arteries narrow over years. The gold
standard for confirming disease is **angiography**. The Cleveland dataset's label is
angiographic narrowing, and its features come from a clinical work-up: an exercise ECG test,
a thallium scan and fluoroscopy. In the dataset:

- `cp` is chest-pain type;
- `oldpeak` is ST depression during exercise;
- `thal` is the thallium scan result;
- `ca` is the number of vessels coloured by fluoroscopy.

**Chronic kidney disease.** Long-term loss of kidney function. It shows up in blood tests
(creatinine, urea, haemoglobin, packed cell volume) and urine tests (specific gravity, albumin,
sugar), and it is linked to hypertension and diabetes.

**Diabetes.** High blood sugar from insufficient insulin or insulin resistance; prediabetes
comes before it. Our dataset is a **telephone health survey** (the CDC's BRFSS, 2015). The
label is what people **reported** being told by a doctor. That is why this module is called a
*health-indicator risk*, never a diagnosis.

All three conditions develop over time and can, to differing degrees, be detected before
symptoms appear. This makes them natural targets for risk models built from clinical and
survey data.

## B2. Key concepts you must be able to explain

| Concept | Simple explanation | Where it shows in the project |
|---|---|---|
| **Class imbalance** | One class is much rarer than the other. Diabetes is 13.9% positive. | Class weighting; PR-AUC reported; SMOTE compared |
| **Data leakage** | Information from the test data leaks into training, making results look better than they are. | Split first; everything fitted inside the pipeline |
| **Cross-validation (CV)** | Split the training data into 5 folds; train on 4, test on 1, and rotate. | All model choices use 5-fold CV |
| **Discrimination (ROC-AUC)** | How well the model ranks positives above negatives. 0.5 is random; 1.0 is perfect. | Main ranking metric |
| **PR-AUC** | Area under the precision–recall curve. More informative under imbalance; a random model scores the prevalence. | Diabetes: 0.431 against a baseline of 0.138 |
| **Calibration** | Whether "30% risk" really means about 30 in 100 such people have the condition. | Platt / isotonic; Brier and ECE |
| **Operating threshold** | The probability above which the model says "yes". 0.5 is only a convention. | Youden's J, chosen on training data |
| **Sensitivity / recall** | Share of real positives that are caught. | Screening priority |
| **Specificity** | Share of real negatives correctly cleared. | Trade-off with sensitivity |
| **External validation** | Testing on data from a different source. It is the strongest evidence of generalisation. | Statlog, rejected by the overlap test |
| **SHAP** | Splits one prediction into contributions from each feature, based on Shapley values from game theory. | Explanation on every result |
| **Association vs. cause** | SHAP shows what the model *uses*, not what *causes* disease. | Explanations are never presented as advice |

## B3. Literature review

The review covers 42 references (the paper's bibliography). The main studies:

### Heart disease

| Study | Data | Method | Reported result |
|---|---|---|---|
| Detrano et al. (1989) | Cleveland and other centres | Original probability algorithm; source of the dataset | — |
| Mohan et al. (2019), *IEEE Access* | Cleveland, 303 records | Hybrid random forest with a linear model | **88.7% accuracy** |
| Guleria et al. (2022), *Electronics* | Same 303 records | SVM, AdaBoost, logistic regression, with SHAP | explained with SHAP |
| Alaa et al. (2019), *PLoS ONE* | UK Biobank, 423,604 participants | Automated ML (AutoPrognosis) | **ROC-AUC 0.774**, against **0.724 for the Framingham score** |

### Chronic kidney disease

| Study | Data | Method | Reported result |
|---|---|---|---|
| Rubini et al. (2015) | UCI CKD, 400 records | Source of the dataset | — |
| Almansour et al. (2019), *Comput. Biol. Med.* | UCI CKD | Neural network; SVM | **99.75%** (neural network), **97.75%** (SVM) accuracy |
| Qin et al. (2020), *IEEE Access* | UCI CKD | k-NN imputation, then random forest + logistic regression | **99.83% accuracy** |
| Ghosh & Khandoker (2024), *Sci. Reports* | Clinical cohort, 491 patients | XGBoost, explainable | **ROC-AUC 0.9689** |

### Diabetes (BRFSS survey data)

| Study | Data | Method | Reported result |
|---|---|---|---|
| Xie et al. (2019), *Prev. Chronic Dis.* | BRFSS 2014, 138,146 respondents | Six model families | **ROC-AUC 0.7182–0.7949** |
| Chowdhury et al. (2024), *Healthcare Analytics* | Imbalanced BRFSS | Oversampling vs. undersampling | compared resampling strategies |
| Dinh et al. (2019), *BMC Med. Inform.* | One national survey | Separate models for CVD and diabetes | separate, not combined |

### Methodology literature (why our protocol looks the way it does)

| Point | Source |
|---|---|
| Tree ensembles are a strong default for tabular data, often beating deep learning | Grinsztajn et al., NeurIPS 2022 |
| Systematic reviews find **no consistent advantage of ML over logistic regression** for clinical prediction | Christodoulou et al., 2019; Nusinovici et al., 2020 |
| Preprocessing or oversampling **before** splitting inflates performance (leakage) | Vandewiele et al., 2021; Kapoor & Narayanan, 2023 |
| Calibration is "the Achilles heel of predictive analytics" | Van Calster et al., *BMC Medicine* 2019 |
| Reporting guidance now asks for calibration, thresholds and subgroup performance | TRIPOD+AI, *BMJ* 2024 |
| Subgroup performance is needed for ethical ML in health care | Chen et al., 2021 |
| External validation is uncommon but essential | Ramspek et al., 2021 |
| PR curves are more informative than ROC under imbalance | Saito & Rehmsmeier, 2015 |
| SHAP gives unified, additive explanations; TreeSHAP computes them exactly for trees | Lundberg & Lee, 2017; Lundberg et al., 2020 |
| Post-hoc explanations give limited assurance for an individual decision | Ghassemi et al., 2021; Rudin, 2019 |
| Equal metrics on the attributes available do not prove a model is fair | Obermeyer et al., *Science* 2019 |

## B4. The existing system

"Existing system" here means how risk models on these datasets are usually built and reported
today, plus traditional clinical risk scores.

**1. Traditional risk scores** (for example the Framingham score for cardiovascular risk):

- simple, published point formulas;
- well understood, but fixed and population-specific;
- one score, one population;
- in the UK Biobank study they were outperformed by machine learning (0.724 against 0.774
  ROC-AUC).

**2. Typical published machine-learning studies** on the UCI datasets:

- train several classifiers and report the **highest accuracy**;
- often use **one split**, with preprocessing, imputation or SMOTE applied to the **whole
  dataset** before splitting;
- report metrics at **threshold 0.5**;
- rarely report **calibration**, **subgroups** or **confidence intervals**;
- when an "external" set is used, rarely check that it is **independent**;
- present feature importance or SHAP plots as if they showed **causes**;
- are usually a notebook or a paper, **not a usable application**, and do not treat user
  health data securely.

**3. Multi-disease "health checker" apps** often add scores from different models into an
"overall health score". This has no meaning, because the models predict different things on
different populations.

### Drawbacks of the existing system

| Drawback | Consequence |
|---|---|
| Accuracy as the headline metric | Misleading under imbalance. For diabetes, predicting "no" for everyone scores about 86%. |
| Default threshold of 0.5 | Our diabetes model at 0.5 catches only 1,032 of 7,047 positive cases. |
| Uncalibrated probabilities | Our uncalibrated diabetes model overstates risk everywhere (ECE 0.236). |
| Leakage from preprocessing before the split | Inflated, non-reproducible results |
| No subgroup analysis | Hidden failures, e.g. sensitivity 0.269 for ages 18–34 |
| Unchecked external data | "Validation" on a copy of the training data |
| No explanation, or explanations read as causes | Users cannot see or question why |
| No working system | Results cannot be used or demonstrated |

## B5. The proposed system and how it addresses each gap

| Existing problem | HealthLens approach |
|---|---|
| Accuracy-driven selection | Rank by `0.4·ROC-AUC + 0.4·PR-AUC + 0.2·Recall`. Accuracy plays no part. |
| Winner reported as "best" | A win is **decisive** only if the margin exceeds both the fold standard deviation and 0.005. None of our three were, and we say so. |
| Threshold 0.5 | Youden's J threshold from training out-of-fold predictions |
| Uncalibrated output | Uncalibrated, Platt and isotonic compared on training out-of-fold Brier score |
| Leakage | Split before any fit. Imputation, scaling, encoding and SMOTE all inside the pipeline. Duplicate rows grouped for diabetes. |
| No subgroups | Age and sex subgroups, with Wilson and Hanley–McNeil 95% intervals and a reliability rule |
| Unchecked external set | Exact-match overlap test. Statlog was rejected, and no external validation is claimed. |
| Black box | SHAP on every prediction, mapped back to original feature names, shown as association |
| Combined health scores | Three separate models; no combined score, by design |
| Paper-only work | Full web app: upload, review, result, PDF report, history, accounts |
| Hidden data problems | Diagnostics: missingness probe, label-conflict ceiling, overlap test |

---

# Part C — Implementation & technical understanding

## C1. System architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│  BROWSER — React web application (HealthLens)                          │
│  sign in → choose → upload / enter values → review → result → history  │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │  JSON over HTTP; httpOnly session cookie
┌──────────────────────────────▼─────────────────────────────────────────┐
│  FASTAPI BACK END            (sign-in required on every model route)   │
│   /extract/{d}      PDF read in memory (pdfplumber); never stored      │
│   /predict/{d}      calibrated probability, decision, band, SHAP       │
│   /scenario/{d}     re-score with changed inputs, side by side         │
│   /analyses         saved results, readable only by their owner        │
│   /auth/*  /models  /analytics  /report  /health                       │
└───────────────┬──────────────────────────────────────┬─────────────────┘
                │                                      │
┌───────────────▼─────────────────────┐   ┌────────────▼───────────────────┐
│ MODEL REGISTRY (loaded once)        │   │ DATABASE (SQLite / Postgres)   │
│ Heart:    XGBoost + Platt  t*=0.644 │   │ users, sessions, resets,       │
│ Kidney:   SVM (raw)        t*=0.579 │   │ login attempts, saved analyses │
│ Diabetes: XGBoost + iso.   t*=0.139 │   │ (uploaded files never stored)  │
└───────────────▲─────────────────────┘   └────────────────────────────────┘
                │ read-only artifacts (models/<disease>/)
┌───────────────┴────────────────────────────────────────────────────────┐
│ OFFLINE TRAINING (ml/ package, run per disease, never in a request)    │
│ UCI data → split → 5-fold CV of 5 families → tune → calibrate →        │
│ threshold → score test once → SHAP → subgroups → diagnostics           │
└────────────────────────────────────────────────────────────────────────┘
```

There are three layers:

1. **Offline ML layer** (`ml/`, `scripts/`): trains and evaluates the models and writes
   artifacts.
2. **Serving layer** (`backend/`): loads the artifacts once, then validates input, scores,
   explains and handles accounts.
3. **Presentation layer** (`frontend/`): the React single-page application.

## C2. Technology stack

### Machine learning and data (Python 3.12)

| Technology | Version | Used for |
|---|---|---|
| **scikit-learn** | 1.7.2 | Pipelines, ColumnTransformer, imputation, scaling, one-hot encoding, logistic regression, random forest, SVM, CV, RandomizedSearchCV, CalibratedClassifierCV, metrics |
| **XGBoost** | 3.0.5 | Gradient-boosted trees (selected for heart and diabetes) |
| **LightGBM** | 4.6.0 | Gradient-boosted trees (candidate) |
| **imbalanced-learn** | 0.14.0 | Pipeline that allows SMOTE inside CV folds |
| **SHAP** | 0.52.0 | TreeExplainer and KernelExplainer |
| **pandas / NumPy / SciPy** | 2.3.0 / 2.5.2 / 1.16.2 | Data handling; search distributions; statistics |
| **matplotlib / seaborn** | 3.10.3 / 0.13.2 | EDA and evaluation figures |
| **ucimlrepo** | 0.0.7 | Downloads the datasets from the UCI repository |
| **joblib** | 1.5.2 | Saves and loads the fitted pipelines |
| **Jupyter** | 1.1.1 | 8 walkthrough notebooks |

### Back end

| Technology | Version | Used for |
|---|---|---|
| **FastAPI** | 0.115.0 | REST API, automatic OpenAPI docs at `/docs` |
| **Uvicorn** | 0.30.6 | ASGI server |
| **Pydantic** | 2.9.1 | Request and response validation, with per-feature ranges |
| **SQLAlchemy** | 2.0.44 | ORM for the database |
| **Alembic** | 1.17.1 | Database schema migrations |
| **SQLite** (dev) / **PostgreSQL** (prod) | — | Accounts, sessions and saved analyses |
| **argon2-cffi** | 25.1.0 | argon2id password hashing |
| **pdfplumber** | 0.11.10 | Reading uploaded PDF reports (text and word positions) |
| **ReportLab** | 5.0.1 | Generating the result PDF and the synthetic sample reports |
| **python-multipart** | 0.0.32 | File upload handling |
| **email-validator** | 2.3.0 | Email validation in the auth schemas |

### Front end

| Technology | Version | Used for |
|---|---|---|
| **React** | 18.3 | UI components |
| **TypeScript** | 5.6 | Type safety |
| **Vite** | 5.4 | Dev server and build; proxies `/api` to the back end on port 8000 |
| **Tailwind CSS** | 3.4 | Styling, with light and dark themes |
| **React Router** | 6.26 | Page routing; everything under `/app` is protected |
| **GSAP** | 3.12.5 | Landing-page animation (the DNA helix) |
| **Geist** (Fontsource) | 5.3.0 | Typeface |

There is no component library and no charting library. The production bundle is about 233 KB
(72 KB gzipped).

### Tooling

| Tool | Used for |
|---|---|
| **pytest** 9.1.1 | 387 automated tests |
| **Git / GitHub** | Version control |
| **LaTeX (IEEEtran)** | Research paper |

## C3. Datasets

All four datasets come from the **UCI Machine Learning Repository** and are downloaded with
`ucimlrepo`. They are cached in `data/raw/`, which is git-ignored.

| Module | Dataset (UCI id) | Records (train / test) | Features | Positive rate | Missing cells | Target |
|---|---|---|---|---|---|---|
| Heart | Heart Disease, Cleveland (45) | 303 (242 / 61) | 13 | 45.9% | 0.2% | `num > 0`: angiographic disease |
| Kidney | Chronic Kidney Disease (336) | 400 (320 / 80) | 24 | 62.5% | 10.5% | `class == ckd` |
| Diabetes | CDC Diabetes Health Indicators (891) | 253,680 (202,719 / 50,961) | 21 | 13.9% | 0% | self-reported prediabetes or diabetes |
| (External) | Statlog Heart (145) | 270 | 13 | — | — | planned for heart validation; **rejected** |

### Heart: 13 features

- **Numeric:** age, `trestbps` (resting systolic BP, mm Hg), `chol` (serum cholesterol,
  mg/dL), `thalach` (maximum heart rate), `oldpeak` (exercise ST depression).
- **Categorical:** `cp` (chest-pain type), `restecg` (resting ECG), `slope` (slope of the peak
  exercise ST segment), `ca` (vessels coloured by fluoroscopy), `thal` (thallium scan).
- **Binary:** sex, `fbs` (fasting blood sugar > 120 mg/dL), `exang` (exercise-induced angina).

**Quirks:** only 6 cells are missing (4 in `ca`, 2 in `thal`, stored as `?`). The original
`num` goes from 0 to 4 and was turned into a binary label.

### Kidney: 24 features

- **Numeric (14):** age, `bp` (diastolic BP), `sg` (urine specific gravity), `al` (albumin),
  `su` (sugar), `bgr` (random glucose), `bu` (blood urea), `sc` (serum creatinine), `sod`,
  `pot`, `hemo` (haemoglobin), `pcv` (packed cell volume), `wbcc`, `rbcc`.
- **Binary (10):** `rbc`, `pc`, `pcc`, `ba` (urine microscopy); `htn`, `dm`, `cad`, `ane`
  (diagnoses); `appet` (appetite); `pe` (pedal edema).

**Quirks:**

- The raw text contains tab and space artefacts (`"\tno"`, `"ckd\t"`), which were cleaned.
- Numbers were stored as text and had to be converted.
- 10.5% of cells are missing, and 38.0% of `rbc` (red blood cells) are missing.
- Only 158 of 400 records (39.5%) are complete. Those complete records are only 27.2%
  positive, against 62.5% overall, so **which tests were recorded is itself linked to the
  label**.

### Diabetes: 21 features

- **Numeric or ordinal:** BMI, `MentHlth` and `PhysHlth` (poor-health days in the last 30),
  `GenHlth` (self-rated health, 1–5), Age group, Education, Income.
- **Binary:** HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity,
  Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, DiffWalk, Sex.

**Quirks:**

- There are no missing values.
- **25,772 rows repeat an earlier row's feature vector exactly.** These duplicates were grouped
  so that identical rows can never sit on both sides of the split.
- The label is **self-reported**.

## C4. The ML pipeline, step by step

This is the protocol run for each disease (paper Fig. 1).

### Step 1: Load, clean and document

`ml/data/loaders.py` loads each dataset from its cached CSV, fixes types, and returns the
features `X`, the label `y` and a `FeatureSpec` (which columns are numeric, categorical or
binary). `reports/<disease>/TARGET.md` records the exact target definition and the feature
dictionary.

### Step 2: Exploratory data analysis (EDA)

`ml/eda/` records:

- shape, types, **missing-value table**, target distribution and imbalance ratio;
- summary statistics, correlation heatmap, histograms and box plots;
- **outliers flagged by the IQR rule but not dropped**, because medical extremes can be real.

The results are in `reports/<disease>/EDA.md`.

### Step 3: Split first (leakage control)

- An **80/20 split**, stratified on the label, with **seed 42**, is made *before anything is
  fitted*.
- **Diabetes:** rows with identical feature vectors are grouped. `GroupShuffleSplit` is used
  for the hold-out and group k-fold for CV. The positive rate stays balanced: 0.1396 in train
  and 0.1383 in test.

### Step 4: Preprocessing, always inside the pipeline

`ml/preprocessing/build_preprocessor.py` builds a `ColumnTransformer`:

| Column type | Steps |
|---|---|
| Numeric | median imputation → `StandardScaler` |
| Categorical | most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")` |
| Binary | most-frequent imputation |

Because the preprocessor is a step **inside** the model pipeline, it is re-fitted on the
training part of every CV fold. The imputation medians and scaling values therefore never
see validation or test data. This is the core of leakage control.

### Step 5: Compare five model families (5-fold CV)

`ml/training/model_zoo.py`:

| Model | Why it is included | Class imbalance handled by |
|---|---|---|
| **Logistic regression** | Interpretable linear baseline; the literature says it is often as good as ML | `class_weight="balanced"` |
| **Random forest** | Bagging of decision trees; robust | `class_weight="balanced"` |
| **SVM (RBF kernel)** | Strong on small, well-separated data | `class_weight="balanced"` |
| **XGBoost** | Gradient boosting; strong on tabular data | `scale_pos_weight` = negatives ÷ positives (training labels only) |
| **LightGBM** | Fast gradient boosting | `class_weight="balanced"` |

**How each algorithm works, briefly:**

- **Logistic regression:** a weighted sum of features passed through a sigmoid to give a
  probability. It is regularised (L1 or L2) to avoid overfitting.
- **Random forest:** many decision trees, each trained on a bootstrap sample with random
  feature subsets. The prediction is the average vote, which reduces variance.
- **SVM:** finds the boundary with the widest margin between classes. The RBF kernel lets it
  draw curved boundaries. `C` controls how strictly errors are penalised, and `gamma` how
  local each point's influence is.
- **XGBoost:** builds trees **one after another**, each correcting the errors of the previous
  ones (gradient boosting), with regularisation (`reg_lambda`, `max_depth`, subsampling).
- **LightGBM:** the same boosting idea, but trees grow leaf-wise and use histogram binning,
  which makes it fast on large data.

**Each family is scored by 5-fold CV** on the training set (stratified, and grouped for
diabetes), reporting mean ± standard deviation of ROC-AUC, PR-AUC, F1, recall and
specificity. Families are ranked by

```
S = 0.4 × ROC-AUC + 0.4 × PR-AUC + 0.2 × Recall
```

This is a screening-oriented score, and **accuracy plays no part in it**.

**The SVM was not run for diabetes.** Its fit time grows about as n^2.28. Measured fits took
1.07 s at 2,000 rows, 4.27 s at 4,000, 17.52 s at 8,000 and 85.09 s at 16,000, which
extrapolates to about 7.7 hours for one fit on 202,719 rows. It was excluded on cost, and
nothing is claimed about how it would have performed.

**SMOTE was compared for diabetes.** SMOTE creates synthetic minority samples; here it ran
inside the CV folds only. It lowered PR-AUC from 0.435 to 0.424 and ROC-AUC from 0.830 to
0.824 compared with class weighting, so **class weighting was kept**.

### Step 6: Tune the top three (RandomizedSearchCV)

The top three families by `S` are tuned by randomised search:

- 30 iterations for random forest, XGBoost and LightGBM, and 20 for the others;
- for diabetes, 15 for the boosters and 10 for the others, because each fit is expensive.

The search spaces are in `ml/training/param_space.py`. For XGBoost they cover `n_estimators`
200–800, `max_depth` 2–8, `learning_rate` 0.01–0.3, `subsample`, `colsample_bytree`,
`min_child_weight` and `reg_lambda`.

The model with the **highest tuned CV ROC-AUC** is selected. The win is called **decisive**
only if its margin exceeds both its own fold standard deviation and 0.005.

### Step 7: Calibrate

Three options are compared for the selected model:

- **Uncalibrated** output;
- **Platt (sigmoid) scaling**: fits a logistic curve that maps scores to probabilities;
- **Isotonic regression**: fits a free-form, step-wise increasing mapping. It needs more data.

The two calibrators are fitted with an inner 3-fold CV. The option chosen is the one with the
lowest **out-of-fold Brier score on the training set**, among options whose ROC-AUC stays
within 0.01 of the uncalibrated model:

```
Brier = (1/N) Σ (p_i − y_i)²        lower is better; 0 is perfect
ECE   = Σ_b (n_b/N) · |observed rate in bin b − mean prediction in bin b|   (10 bins)
```

### Step 8: Choose the operating threshold

```
t* = argmax_t [ Sensitivity(t) + Specificity(t) − 1 ]     (Youden's J)
```

This is computed on **out-of-fold predictions on the training set** and then applied
unchanged to the test set.

### Step 9: Score the test set once

The test set is scored once, with all metrics at both 0.5 and t\*. Nothing is changed after
seeing test results.

### Step 10: Explain with SHAP

- SHAP is computed on the **uncalibrated base model**:
  - **TreeSHAP** (exact and fast) for XGBoost, in log-odds;
  - **KernelSHAP** (model-agnostic) for the SVM, in probability.
- One-hot columns are summed back onto their original feature, so the user sees "chest-pain
  type", not `cp_4.0`.
- **Additivity was verified** (base value plus contributions equals the model output), to a
  maximum error of 1.4×10⁻⁶ (heart), 1.1×10⁻¹⁶ (kidney) and 3.3×10⁻⁶ (diabetes).

### Step 11: Subgroups (fairness analysis)

- Test performance at t\* is broken down by **sex** (not recorded in the CKD data) and by
  **age band**.
- Intervals are 95%: **Wilson** for sensitivity and specificity, **Hanley–McNeil** for
  ROC-AUC.
- A subgroup is **reliable** only if it has at least 20 records and at least 10 of each class.
- A difference is **material** only if the two intervals do not overlap and the gap is at
  least 0.05.

### Step 12: Data diagnostics

- **Missingness-only probe:** a model trained only on *which values are missing*.
- **Label-conflict ceiling:** identical feature vectors with different labels put a limit on
  the best possible accuracy.
- **External-overlap test:** exact matching on all 13 features against the development data,
  allowing at most 5% overlap.

### Step 13: Save the artifacts

`models/<disease>/` holds:

| File | Contents |
|---|---|
| `pipeline.joblib` | the calibrated pipeline |
| `base_pipeline.joblib` | the uncalibrated pipeline, used for SHAP |
| `metadata.json` | the model card data |
| `MODEL_CARD.md` | intended use, limits and metrics |
| `serving.json` | threshold, risk bands, feature ranges from **training data only**, explainer profile |
| `shap_background.joblib` | the 200 training rows used as the SHAP background |

## C5. Results

### Cross-validated comparison (training set, 5 folds)

ROC-AUC is mean ± fold standard deviation.

| Model | Heart ROC-AUC | Heart tuned | Kidney ROC-AUC | Kidney tuned | Diabetes ROC-AUC | Diabetes tuned |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9067 ± 0.0357 | 0.9074 | 0.9990 ± 0.0021 | – | 0.8221 ± 0.0012 | 0.8221 |
| Random forest | 0.9015 ± 0.0350 | 0.9061 | 0.9996 ± 0.0005 | 0.9998 | 0.8049 ± 0.0023 | – |
| SVM (RBF) | 0.8770 ± 0.0349 | – | **1.0000 ± 0.0000** | **1.0000** | not run (cost) | – |
| XGBoost | **0.8801 ± 0.0316** | **0.9079** | 0.9971 ± 0.0038 | – | **0.8301 ± 0.0014** | **0.8304** |
| LightGBM | 0.8583 ± 0.0275 | – | 0.9990 ± 0.0016 | 0.9996 | 0.8288 ± 0.0014 | 0.8301 |

**Selection margins (none decisive):**

- **Heart:** logistic regression ranked first before tuning. After tuning, XGBoost (0.9079)
  led by only **0.0005**, far inside its standard deviation of 0.0316.
- **Kidney:** all five families were above 0.99. The SVM (1.0000) led the random forest
  (0.9998) by **0.0002**; ROC-AUC is saturated here and cannot separate them.
- **Diabetes:** XGBoost (0.8304) led LightGBM (0.8301) by **0.0003**, against a standard
  deviation of 0.0014.

→ **The choice of algorithm is not presented as a finding.** A different seed could reorder
the models.

**Final hyper-parameters:**

- **Heart XGBoost:** `max_depth` 2, 295 trees, learning rate 0.0111.
- **Kidney SVM:** C = 8.47, gamma = 0.0248.
- **Diabetes XGBoost:** `max_depth` 4, 766 trees, learning rate 0.0269.

### Held-out test set (scored once)

| Model | Threshold | Sens. | Spec. | Prec. | F1 | Acc. | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| **Heart** XGBoost + Platt (n=61) | 0.5 | 0.893 | 0.879 | 0.862 | 0.877 | 0.885 | **0.953** | 0.950 | 0.089 |
| | t\*=0.644 | 0.821 | 0.939 | 0.920 | 0.868 | 0.885 | | | |
| **Kidney** SVM (n=80) | 0.5 | 0.960 | 0.967 | 0.980 | 0.970 | 0.963 | **0.999** | 0.999 | 0.013 |
| | t\*=0.579 | 0.960 | 1.000 | 1.000 | 0.980 | 0.975 | | | |
| **Diabetes** XGBoost + isotonic (n=50,961) | 0.5 | 0.146 | 0.983 | 0.579 | 0.234 | 0.867 | **0.832** | 0.431 | 0.096 |
| | t\*=0.139 | 0.798 | 0.709 | 0.306 | 0.442 | 0.721 | | | |

**How to read this table:**

- **Heart:** t\* trades some sensitivity (0.893 → 0.821) for specificity (0.879 → 0.939).
- **Kidney:** 2 errors in 80 records at t\*, both missed positives.
- **Diabetes:** at 0.5 the model catches **1,032 of 7,047** positive cases. At t\* it catches
  **5,626**. Accuracy *falls* from 0.867 to 0.721 while the model becomes far more useful for
  screening, which is exactly why accuracy was not used for selection.
- **Diabetes PR-AUC** of 0.431 should be compared with the prevalence of 0.138, which is what a
  random model would score.

### Calibration

| Model | Option | Training out-of-fold Brier | Training out-of-fold ROC-AUC | Test Brier |
|---|---|---|---|---|
| Heart | Uncalibrated | 0.12978 | 0.8966 | 0.10030 |
| | **Platt** ✔ | **0.12846** | 0.8940 | 0.08933 |
| | Isotonic | 0.13088 | 0.8807 | 0.08082 |
| Kidney | **Uncalibrated** ✔ | **0.00767** | 0.9999 | 0.01268 |
| | Platt | 0.01401 | 0.9995 | 0.01344 |
| | Isotonic | 0.00772 | 0.9996 | 0.00716 |
| Diabetes | Uncalibrated | 0.17466 | 0.8303 | 0.17358 |
| | Platt | 0.09693 | 0.8305 | 0.09615 |
| | **Isotonic** ✔ | **0.09662** | 0.8304 | 0.09593 |

- **Diabetes:** the class-weighted model **overestimates risk everywhere**. Isotonic
  calibration took the test ECE from **0.236 to 0.002** and the Brier score from 0.174 to
  0.096, with ROC-AUC changing by only −0.0002.
- **Heart:** Platt scaling reduced the Brier score from 0.100 to 0.089, and ECE from 0.124 to
  0.077.
- **Kidney:** the uncalibrated SVM was kept; its test ECE is 0.036.
- **Isotonic would have scored a lower *test* Brier** for heart and kidney. We report this to
  show the **test set did not influence the choice**.

### Explanations: global SHAP ranking

| Disease | Top features (mean absolute SHAP value) |
|---|---|
| Heart (log-odds) | `thal` 0.569, `ca` 0.552, `cp` 0.509; then sex, `slope`, `oldpeak` at about 0.19 |
| Kidney (probability) | specific gravity 0.076, packed cell volume 0.070, haemoglobin 0.065, albumin 0.048 |
| Diabetes (log-odds) | self-rated general health 0.653, high BP 0.444, BMI 0.415, age 0.404, high cholesterol 0.298 |

The leading CKD features are lab markers that usually *accompany* established disease; they
are not early risk factors. The leading diabetes feature is a self-assessment taken from the
same survey as the label.

### Subgroups (diabetes; all 6 subgroups are reliable)

| Subgroup | Finding |
|---|---|
| Age 18–34 vs 65+ | sensitivity **0.269 → 0.860**; specificity **0.985 → 0.502** (prevalence rises from 2.5% to 20.5%) |
| Age 18–34 vs 65+ | ROC-AUC **0.858 [0.816, 0.901]** vs **0.768 [0.759, 0.778]**: older respondents are ranked less well |
| Women vs men | specificity 0.738 vs 0.670 |

Heart and kidney test sets are too small for subgroup conclusions. Only 1 of 6 heart subgroups
(men, n=41) and none of the 4 CKD age bands met the reliability rule.

### Diagnostics and the rejected external validation

- **CKD:** a model using only *which values are missing* reached ROC-AUC **0.802**. Much of the
  signal is in **which tests were ordered**, not their values.
- **Heart:** the same probe scored 0.439, so there is no missingness signal.
- **Diabetes:** 1,640 rows have identical features but conflicting labels. This caps accuracy
  at 0.9935, far above the measured 0.867, so label noise does not explain the model's errors.
- **Statlog external validation was rejected:**
  - all **270** Statlog records exactly match a Cleveland record on all 13 features, with the
    same label;
  - **222 (82.2%)** of them are in the heart model's own training split;
  - scored on these records, the model gets ROC-AUC 0.940. That looks plausible, and **only the
    overlap test revealed the contamination**.

  → **No external validation is claimed for any model.**

## C6. Back end (FastAPI)

**Start-up.** The model registry (`backend/services/registry.py`) loads, for all three
diseases, the pipelines, model cards, `serving.json` files and SHAP explainers. This happens
**once, at start-up**, and takes about 7 seconds (mostly the kidney KernelExplainer). After
that, **no request path trains, resamples or reads a dataset.**

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and per-module status (**public**) |
| POST | `/auth/signup` `/auth/login` `/auth/logout` `/auth/logout-all` | Accounts and sessions |
| GET | `/auth/me` `/auth/sessions` | Current user; active sessions |
| POST | `/auth/password` `/auth/forgot` `/auth/reset` | Change or reset password |
| DELETE | `/auth/account` | Delete the account and all its data |
| GET | `/models`, `/models/{d}`, `/models/{d}/schema` | Model cards; input schema (ranges, options) |
| GET | `/samples/{d}` | Worked examples from the held-out test split |
| POST | `/extract/{d}` | Read the model's fields out of an uploaded PDF |
| GET | `/demo-reports/{d}` (and `/{case_id}`) | List or download the synthetic sample reports |
| POST | `/predict/heart`, `/predict/kidney`, `/predict/diabetes` | Score one case |
| POST | `/scenario/{d}` | Re-score with changed inputs, both results side by side |
| POST | `/report/{d}` | Generate the take-away PDF |
| GET | `/analytics/{d}`, `/analytics/{d}/figures/{name}` | Saved metrics, comparison, SHAP, calibration, fairness |
| POST/GET/PATCH/DELETE | `/analyses`, `/analyses/{id}` | Save, list, rename or delete your analyses |

There are **separate `/predict` routes per disease**, and no combined endpoint, so heart values
can never be sent to the kidney model.

### What a prediction contains

- `probability`: the **calibrated** probability.
- `flagged`: the **decision** at the model's own threshold (for diabetes, 0.1388 rather than
  0.5).
- `risk_band`: low `[0, t/2)`, moderate `[t/2, t)` or high `[t, 1]`.
  - Anchored on t, so `flagged` is true exactly when the band is "high".
  - The project first used fixed cut-offs (0.33 / 0.66). On the diabetes test set that grid
    labelled 86.8% of rows "low", including cases the model flags, so it was replaced.
- `explanation`: per-feature SHAP contributions (from the uncalibrated model; the response
  also returns `uncalibrated_probability`).
- `imputed_features`: fields the user left blank, filled with the training median or mode,
  with a warning.
- `extrapolated_features`: values outside the training range, with a warning.
- The **disclaimer** and the **external-validation status**.

### PDF extraction (`ml/extraction/extractor.py`)

**No AI or LLM is used, deliberately.**

1. pdfplumber reads words with their positions, **in memory**. The file is never stored.
2. Words are grouped into lines.
3. Each line is matched against known label aliases.
4. The value is parsed against that field's own schema.
5. Each field comes back as **found**, **needs review** (out of range) or **missing**.

A missing value is **never guessed**, and a coded field can only take options the model was
trained on. The user then reviews everything on the Review screen.

### Scenario tool

The scenario tool re-scores a case with changed inputs and shows both estimates, labelled
*"Illustrative model scenario, not a prediction of real medical risk."* It warns when a
non-modifiable (age, sex) or disease-consequence feature is changed.

### Security

| Measure | Detail |
|---|---|
| Sign-in required | Every model, upload, report and history route needs a session |
| Session | A random 256-bit token in an **httpOnly cookie**; only its SHA-256 hash is stored. It can be revoked immediately. Lifetime is 14 days, with a 7-day idle limit. |
| Passwords | **argon2id** (64 MiB, 3 passes, 4 lanes; parameters pinned) |
| Sign-in failures | Identical message and timing, so the response cannot reveal whether an account exists |
| Rate limits | Stored in the database: login 5 failures per address per 15 min; reset 3 per hour |
| Password change or reset | Ends the other sessions (a reset ends all of them) |
| Data minimisation | `/predict` never writes. Values are saved only when the user clicks save. Uploaded PDFs are never stored. |
| Ownership | Each saved analysis is readable only by its owner |
| Deletion | A real `DELETE` with cascade, not a hidden "deleted" flag |
| Production checks | Refuses to start without https, a Postgres database and explicit CORS origins |
| Secrets | `.env` and the database are git-ignored |

### Database tables

`users`, `user_sessions`, `password_resets`, `login_attempts`, `analyses`. They are managed by
**Alembic migrations** (2 versions).

## C7. Front end (React)

**User flow:**

```
Landing → Sign in → Dashboard (choose assessment) → Upload PDF / enter manually
        → Review (confirm values) → Result (estimate + SHAP) → PDF report / Save → History
```

| Page | What it does |
|---|---|
| Landing | What the tool is and is not, with an animated DNA helix (GSAP) |
| Sign in / Sign up / Forgot / Reset | Account pages |
| Dashboard | Choose heart, kidney or diabetes |
| Start | Upload a report, try a sample report, or choose manual entry |
| Intake | Guided manual form |
| Review | Every field marked found / needs review / missing; the user confirms or edits |
| Result | Probability, decision, band, and SHAP factors in plain language |
| About | The research details for that model: metrics, protocol, calibration, subgroups, limitations |
| History / HistoryDetail | Saved analyses: rename, delete, reopen |
| Account | Sessions, password change, account deletion |

**Design points:**

- Upload, paste and manual entry all lead to the **same Review screen** and produce the **same
  request**.
- Everything under `/app` is protected, and `?next=` redirects are validated against open
  redirects.
- Light and dark themes are supported.

## C8. Testing and quality

**387 automated tests** (pytest), including:

| Area | Examples |
|---|---|
| Leakage | the preprocessor is fitted only on training folds; SMOTE runs only inside folds |
| Data | loaders, target definitions, row counts |
| Metrics | metric formulas, calibration, threshold selection |
| Shipped models | artifacts load; probabilities are in [0, 1]; SHAP additivity holds |
| External validation | overlap test |
| Fairness | subgroup metrics and intervals |
| Extraction | never invents values; out-of-range values are flagged |
| API | status codes; `flagged == (band == "high")` |
| Auth and access control | the public routes are exactly the intended set; identical failure timing; cascade delete works on SQLite |

Other quality checks:

- `RANDOM_STATE = 42` everywhere, pinned dependency versions, and cached raw data, for
  reproducibility.
- The paper's `check_numbers.py` checks that every number in the paper matches the saved
  results.

## C9. Repository layout

```
medicl/
├── ml/                 data, eda, preprocessing, training, evaluation, explainability,
│                       fairness, external, extraction, reports, serving
├── backend/            FastAPI: main.py, routes/, schemas/, services/, db, security
├── frontend/           React + Vite + Tailwind (src/pages, src/components)
├── models/<disease>/   pipelines, metadata, MODEL_CARD.md, serving.json
├── reports/<disease>/  EDA, SELECTION.md, metrics, calibration, fairness, figures
├── notebooks/          8 walkthrough notebooks (read results, never retrain)
├── scripts/            train_heart.py, train_kidney.py, train_diabetes.py, export_serving_assets.py
├── demo_reports/       12 synthetic sample PDFs
├── migrations/         Alembic database migrations
├── tests/              387 tests
└── config.py           seed, paths, disease registry, disclaimer, risk bands
```

## C10. How to run

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m alembic upgrade head          # creates the database
uvicorn backend.main:app --reload       # API on http://localhost:8000 (docs at /docs)
npm --prefix frontend install
npm --prefix frontend run dev           # app on http://localhost:5173
```

To retrain (optional):

```bash
python -m scripts.train_heart
python -m scripts.export_serving_assets
```

## C11. Limitations and future work

**Limitations:**

- All results come from one held-out split of one public dataset per disease.
- The heart and CKD test sets are small (61 and 80 records), so their metrics are uncertain.
- There is **no external validation**; the only candidate cohort duplicated the training data.
- The diabetes label and features are self-reported, from a cross-sectional survey from 2015.
- Subgroups are limited to sex and age, and sex is not recorded for CKD.
- SHAP uses one background sample and was not tested for stability.
- Youden's J weighs both error types equally. Real use would set the threshold from the costs
  of each error in its own setting.

**Future work:**

- bootstrap confidence intervals or repeated CV for the test metrics;
- independent external cohorts for all three conditions;
- per-subgroup thresholds, which could fix the threshold-driven part of the age gap (but not
  the lower ROC-AUC for older respondents);
- SHAP stability testing;
- more subgroup attributes, where datasets record them.

---

# Part D — Viva questions and answers

**Q1. Why not just report accuracy?**
Under imbalance, accuracy misleads. Diabetes is 13.9% positive, so always answering "no" scores
about 86%. Our diabetes model's accuracy *fell* from 0.867 to 0.721 when we moved to the
proper threshold, while sensitivity rose from 0.146 to 0.798. So we ranked models by ROC-AUC,
PR-AUC and recall instead.

**Q2. Why is the threshold not 0.5?**
0.5 is a convention, not a property of the model. After class weighting and calibration, the
best trade-off sits elsewhere. We chose t\* by maximising Youden's J on training out-of-fold
predictions: 0.644 for heart, 0.579 for kidney and 0.139 for diabetes. For diabetes, 0.5
misses most positive cases.

**Q3. What is calibration, and why did it matter?**
Calibration means a predicted 30% corresponds to an observed rate of about 30%. Class
weighting pushes probabilities up. Our uncalibrated diabetes model overestimated risk
everywhere (ECE 0.236). Isotonic calibration fixed this (ECE 0.002) without changing the
ranking (ROC-AUC −0.0002).

**Q4. Platt vs. isotonic, what's the difference?**
Platt fits a sigmoid (2 parameters), which is stable on small data. Isotonic fits any
increasing step function, which is more flexible but needs more data. Each disease chose on
training out-of-fold Brier score: Platt for heart (small data), isotonic for diabetes (large
data), and none for kidney.

**Q5. What is data leakage, and how did you prevent it?**
Leakage is when information from evaluation data reaches training. We split first, before any
fitting. All imputation, scaling, encoding and SMOTE are pipeline steps, re-fitted inside each
CV fold. For diabetes we also grouped identical rows, so the same person-profile can't be in
both train and test. Tests enforce this.

**Q6. Why XGBoost, and is it the "best" model?**
It had the highest tuned CV ROC-AUC for heart and diabetes, but only by 0.0005 and 0.0003,
well within fold-to-fold variation. We deliberately **do not claim** it is better. This matches
the literature (Christodoulou 2019; Nusinovici 2020): ML often doesn't beat logistic
regression.

**Q7. Why is the kidney model almost perfect (0.999)? Is it overfitting?**
It is not overfitting in the usual sense, because the test set was held out. But the result
is a property of the dataset:

- the CKD label was assigned clinically, most likely from the same lab values the model sees;
- a model using only the *pattern of missing values* already scores 0.802.

So the high number does not mean clinical usefulness. The same applies to the 99%+
accuracies in the literature.

**Q8. Why wasn't the SVM run for diabetes?**
Cost. SVM training time grew as about n^2.28, which extrapolates to about 7.7 hours for a
single fit on 202,719 rows, before any tuning. We excluded it and claim nothing about its
performance.

**Q9. Why class weighting instead of SMOTE?**
We tested both for diabetes. SMOTE (inside the folds) lowered PR-AUC from 0.435 to 0.424 and
ROC-AUC from 0.830 to 0.824. Class weighting is also simpler and creates no synthetic
patients.

**Q10. What is SHAP?**
SHAP comes from Shapley values in cooperative game theory. It splits one prediction into
contributions from each feature, so that base value + sum of contributions = model output. We
verified this additivity to about 10⁻⁶. We use TreeSHAP (exact and fast) for XGBoost and
KernelSHAP for the SVM.

**Q11. Does SHAP tell you what causes disease?**
No. It tells you what the **model relies on**. For example, self-rated general health is the
top diabetes feature, but changing your answer would not change your risk. The app shows
explanations as "what influenced this estimate", never as advice.

**Q12. Why is SHAP computed on the uncalibrated model?**
TreeSHAP needs the tree model itself; the calibration layer sits on top of it. Calibration is
a monotonic mapping, so the signs and ranking of contributions carry over. The API returns
both the uncalibrated and calibrated probabilities, so nothing is hidden.

**Q13. What happened with external validation?**
Statlog Heart was planned as the external set. Our overlap test found all 270 records exactly
match Cleveland records, and 222 (82.2%) are in our training split. The model scored 0.940
there, which *looks* like a successful validation. We rejected it, and we claim no external
validation.

**Q14. What fairness analysis did you do?**
We broke down performance by age and sex, with 95% intervals and a minimum-size rule. For
diabetes:

- sensitivity rises from 0.269 (ages 18–34) to 0.860 (65+);
- ROC-AUC is lower for 65+ (0.768 against 0.858), so older respondents are ranked less well.

Having sex and age only, we cannot call the model "fair" (Obermeyer 2019).

**Q15. Why not combine the three into one health score?**
They predict different things (angiographic disease, clinical CKD, a self-reported diabetes
diagnosis), on different populations, each calibrated separately. A sum or average would have
no meaning.

**Q16. How does PDF upload work? Why not use an LLM?**
pdfplumber reads the text and word positions in memory. We match labels to the model's fields
and parse each value against that field's schema. A deterministic parser cannot hallucinate a
value; an LLM could. Anything not found stays blank, and anything out of range is flagged for
review. The user confirms everything before prediction. The file is never saved.

**Q17. How do you handle missing inputs?**
Blank fields are filled with the training median or mode by the same pipeline, and the
response lists them as `imputed_features` with a warning. If more than half the input is
imputed, the result says it mostly describes an average profile.

**Q18. Why cookies instead of JWT?**
An opaque token in an **httpOnly** cookie has several advantages:

- JavaScript cannot read it, which protects against XSS;
- it can be revoked instantly by deleting the database row;
- the database stores only its hash, so a database dump is not credentials.

A JWT in localStorage would trade revocability for a signing secret, which is the wrong
trade-off for health data.

**Q19. Why argon2id for passwords?**
It is a deliberately slow, memory-hard hash (64 MiB, 3 passes) that resists GPU brute force.
It won the Password Hashing Competition and is specified in RFC 9106.

**Q20. Why tree models and not deep learning?**
The data is small and tabular (303 and 400 records for heart and kidney). Tree ensembles are
a strong default for tabular data (Grinsztajn et al., 2022), and deep networks would overfit.

**Q21. How is the risk band decided?**
The bands are anchored on the model's own threshold t: low `[0, t/2)`, moderate `[t/2, t)` and
high `[t, 1]`. So "high" always means the model flags the case. Fixed 0.33/0.66 cut-offs put
86.8% of diabetes cases in "low", including flagged ones.

**Q22. How do you know your numbers are real?**

- Every metric comes from saved training runs with a fixed seed (42).
- The figure script re-scores each model and refuses to draw anything if the numbers differ
  from the saved metrics.
- The paper's number checker matches all 400 numbers in the paper to the saved results.
- 387 tests cover leakage, artifacts and the API.

**Q23. What are the main limitations?**

- one split of one dataset per disease;
- small heart and CKD test sets;
- no external validation;
- a self-reported diabetes label from a 2015 survey;
- subgroups limited to sex and age;
- SHAP stability untested.

It is a research and education tool, not a diagnosis.

**Q24. What would you do next?**

- bootstrap confidence intervals;
- independent external cohorts;
- per-subgroup thresholds;
- SHAP stability checks;
- more subgroup attributes.

---

## Metric cheat-sheet

| Metric | Formula / meaning |
|---|---|
| Sensitivity (recall) | TP / (TP + FN): share of positives caught |
| Specificity | TN / (TN + FP): share of negatives cleared |
| Precision | TP / (TP + FP): share of flagged cases that are positive |
| F1 | 2·P·R / (P + R) |
| Accuracy | (TP + TN) / all |
| ROC-AUC | Probability that a random positive is ranked above a random negative |
| PR-AUC | Area under precision vs. recall; a random model scores the prevalence |
| Brier score | Mean squared error of the probabilities; lower is better |
| ECE | Weighted average gap between predicted and observed rates across 10 bins |
| Youden's J | Sensitivity + Specificity − 1; the threshold maximises it |
| Wilson interval | Confidence interval for a proportion that behaves well at small n |
| Hanley–McNeil | Confidence interval for ROC-AUC |
