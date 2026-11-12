/** Shapes returned by the FastAPI backend. Mirrors backend/schemas/responses.py. */

export type Disease = "heart" | "kidney" | "diabetes";

export interface FeatureSpec {
  name: string;
  kind: "numeric" | "categorical" | "binary";
  description: string;
  label: string;
  /** Training unit ("g/dL", "mm Hg"), or "" for coded and dimensionless fields. */
  unit: string;
  group: string;
  tier: "core" | "optional";
  shap_rank: number;
  shap_mean_abs: number;
  /** This field's share of the model's total attribution mass. Coverage sums these. */
  shap_mass_share: number;
  options: { value: number; label: string }[] | null;
  categories?: number[];
  observed_min?: number;
  observed_max?: number;
  observed_median?: number;
  hard_min?: number;
  hard_max?: number;
  n_missing_in_training: number;
}

export interface GroupSpec {
  id: string;
  label: string;
  help: string;
  order: number;
}

export interface SchemaResponse {
  disease: Disease;
  module: string;
  positive_class_meaning: string;
  feature_order: string[];
  groups: GroupSpec[];
  range_note: string;
  tier_note: string;
  value_label_source: string;
  dataset_notes: string;
  features: FeatureSpec[];
  disclaimer: string;
}

export interface ModelSummary {
  disease: Disease;
  module: string;
  positive_class_meaning: string;
  model_name: string;
  calibration: string;
  version: string;
  n_train: number;
  n_test: number;
  roc_auc_test: number;
  operating_threshold: number;
  external_validation: { status: string; summary: string; dataset?: string };
  explainer: { kind: string; explain_one_median_ms: number };
  limitations: string[];
  disclaimer: string;
}

export interface Contribution {
  feature: string;
  value: number | null;
  contribution: number;
  description: string;
}

export interface Explanation {
  method: string;
  explainer: string;
  base_value: number;
  uncalibrated_probability: number;
  note: string;
  contributions: Contribution[];
}

export interface PredictionResponse {
  disease: Disease;
  module: string;
  positive_class_meaning: string;
  probability: number;
  flagged: boolean;
  threshold: number;
  threshold_rule: string;
  risk_band: { label: string; lower: number; upper: number; note: string };
  model_name: string;
  calibration: string;
  model_version: string;
  n_features_expected: number;
  n_features_provided: number;
  imputed_features: string[];
  extrapolated_features: {
    feature: string;
    value: number;
    observed_min: number;
    observed_max: number;
    note: string;
  }[];
  warnings: string[];
  explanation: Explanation | null;
  disclaimer: string;
}

export interface SampleCase {
  id: string;
  recorded_label: number;
  recorded_label_meaning: string;
  features: Record<string, number | null>;
}

export interface SamplesResponse {
  disease: Disease;
  note: string;
  cases: SampleCase[];
  disclaimer: string;
}

export interface ScenarioResponse {
  disease: Disease;
  module: string;
  label: string;
  baseline: PredictionResponse;
  modified: PredictionResponse;
  changed_features: { feature: string; from: number | null; to: number | null; description: string }[];
  probability_delta: number;
  band_changed: boolean;
  flag_changed: boolean;
  warnings: string[];
  disclaimer: string;
}

// --- document extraction ---------------------------------------------------------------

export type ExtractionStatus = "found" | "needs_review" | "missing";

export interface ExtractedField {
  name: string;
  label: string;
  unit: string;
  value: number | null;
  /** Human-readable rendering of the value ("Poor", "9.6"), or "—" if absent. */
  display: string;
  /** The line the value was read from, for provenance. */
  raw_text: string;
  page: number | null;
  status: ExtractionStatus;
  confidence: "high" | "medium" | "low";
  note: string;
}

export interface ExtractionResult {
  disease: Disease;
  module: string;
  /** How the document was read: its PDF text layer, or text recognition on a scan or photo. */
  source: "pdf_text" | "pdf_scan" | "image";
  n_expected: number;
  n_found: number;
  n_needs_review: number;
  n_missing: number;
  pages: number;
  note: string;
  warnings: string[];
  fields: ExtractedField[];
  disclaimer: string;
}

export interface DemoReportCase {
  id: string;
  /** 1..n, in an order that does not reveal the outcome. */
  example: number;
  recorded_label: number;
  recorded_label_meaning: string;
  filename: string;
  available: boolean;
}

export interface DemoReportsResponse {
  disease: Disease;
  cases: DemoReportCase[];
  note: string;
  disclaimer: string;
}

/**
 * How a field came to have (or not have) its value.
 *
 * `unavailable` and `blank` both reach the model as missing, but they are kept apart
 * on purpose: "I had this test and it was not recorded" is a different statement from
 * "I have not answered yet", and only the first is a considered answer. The review
 * screen refuses to run while anything is still `blank`.
 *
 * `extracted` and `flagged` both came from a document: the first was read cleanly, the
 * second could not be read confidently and must be looked at before anything runs.
 */
export type FieldStatus =
  | "entered"
  | "sample"
  | "extracted"
  | "flagged"
  | "unavailable"
  | "blank";

export interface FieldState {
  value: number | null;
  status: FieldStatus;
}

export type IntakeValues = Record<string, FieldState>;

// --- accounts ----------------------------------------------------------------------------

export interface User {
  id: string;
  email: string;
  display_name: string | null;
  /** What the greeting shows. The local part of the address when no name was given. */
  greeting_name: string;
  created_at: string;
}

export interface SignInResponse {
  user: User;
  expires_at: string;
}

export interface SessionSummary {
  id: string;
  created_at: string;
  last_seen_at: string;
  user_agent: string | null;
  current: boolean;
}

// --- saved analyses ------------------------------------------------------------------

export type SourceKind = "upload" | "manual" | "sample";

export interface AnalysisSummary {
  id: string;
  disease: Disease;
  module: string;
  created_at: string;
  label: string | null;
  source_kind: SourceKind;
  source_document: string | null;
  probability: number;
  flagged: boolean;
  /** Stored with the row: the band means nothing without the threshold that defined it. */
  threshold: number;
  band_label: string;
  model_name: string;
  model_version: string;
  /** False once the live model is no longer the one that produced this result. */
  model_is_current: boolean;
}

export interface AnalysisDetail extends AnalysisSummary {
  features: Record<string, number | null>;
  band_lower: number;
  band_upper: number;
  calibration: string;
  imputed_features: string[];
  explanation: Explanation | null;
  warnings: string[];
  current_model_version: string | null;
  disclaimer: string;
}

export interface AnalysisPage {
  total: number;
  limit: number;
  offset: number;
  items: AnalysisSummary[];
  note: string;
}

// ---------------------------------------------------------------------------------------
// Health Picture (GET /picture, GET|PATCH /profile)
// ---------------------------------------------------------------------------------------

export interface ProfileValues {
  age: number | null;
  sex: "female" | "male" | null;
  systolic_bp: number | null;
  total_cholesterol: number | null;
  hdl: number | null;
  creatinine: number | null;
  bmi: number | null;
  diabetes: boolean | null;
  diabetes_medicine: "none" | "oral" | "insulin" | null;
  hba1c: number | null;
  uacr: number | null;
  high_bp: boolean | null;
  bp_medicine: boolean | null;
  statin: boolean | null;
  heart_disease: boolean | null;
  smoking: "never" | "former" | "current" | null;
  african_american: boolean | null;
}

export type ProfileField = keyof ProfileValues;

export interface KnownValue {
  value: number | boolean | string;
  source: string;
}

export interface ProfileResponse {
  values: ProfileValues;
  updated_at: string | null;
  known_from_checks: Record<string, KnownValue>;
}

export interface PictureCheck {
  analysis_id: string;
  band: string;
  probability: number;
  saved_at: string;
}

export interface HeadsUp {
  organ: "kidneys" | "heart";
  because: string[];
  fact: string;
  ask: string;
  sources: { name: string; url: string }[];
}

export interface OutlookInput {
  key: string;
  label: string;
  value: number | boolean | string;
  source: string;
}

export interface OutlookCard {
  organ: "kidneys" | "heart";
  years: number;
  measures: string;
  equation: string;
  url: string;
  state: "ready" | "missing" | "not_applicable" | "pending";
  probability?: number;
  reason?: string;
  missing?: { field: ProfileField; label: string }[];
  inputs?: OutlookInput[];
}

export interface PictureResponse {
  checks: Record<Disease, PictureCheck | null>;
  heads_ups: HeadsUp[];
  outlook: OutlookCard[];
  known: Record<string, KnownValue>;
  profile_updated_at: string | null;
  disclaimer: string;
}
