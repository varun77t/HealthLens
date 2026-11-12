import type { FeatureSpec } from "../types";

/**
 * Everyday wording for the result and for lab terms.
 *
 * The model's feature dictionary names things the way the source datasets do ("Pus cell
 * clumps", "cells/cumm", a bare 0-5 code). This file is the translation layer the screens
 * use, so the dataset wording never has to change and the plain wording lives in one place.
 */

// ---------------------------------------------------------------------------------------
// The risk figure
// ---------------------------------------------------------------------------------------

/**
 * A whole-number percentage, with the extremes stated as ranges.
 *
 * "100.0%" reads as a certainty and "0.2%" as an all-clear, and neither is what an estimate
 * from a handful of values can claim. One decimal place is false precision either way.
 */
export function formatRisk(probability: number): string {
  const pct = probability * 100;
  if (pct < 1) return "under 1%";
  if (pct > 99) return "over 99%";
  return `${Math.round(pct)}%`;
}

export type Band = "low" | "moderate" | "high";

/** What to do next, in one line, by risk level. Advice to talk to a doctor, never a diagnosis. */
export const NEXT_STEP: Record<Band, string> = {
  high: "Worth sharing these results with your doctor soon.",
  moderate: "Worth mentioning to your doctor at your next check-up.",
  low: "Nothing here stood out strongly. Regular check-ups are still a good idea.",
};

/** The colour that carries the level, so High and Low no longer look the same. */
export const BAND_TONE: Record<Band, { text: string; dot: string }> = {
  high: { text: "text-attention", dot: "bg-attention" },
  moderate: { text: "text-ink", dot: "bg-attention" },
  low: { text: "text-steady", dot: "bg-steady" },
};

export function asBand(label: string): Band {
  return label === "high" || label === "moderate" ? label : "low";
}

// ---------------------------------------------------------------------------------------
// Lab terms
// ---------------------------------------------------------------------------------------

/** One plain sentence per field, keyed by feature name. Shown under the label. */
const PLAIN: Record<string, string> = {
  // kidney: urine
  sg: "How concentrated your urine is.",
  al: "Protein (albumin) in urine, on a 0 to 5 scale where 0 means none.",
  su: "Sugar in urine, on a 0 to 5 scale where 0 means none.",
  rbc: "Whether red blood cells were seen in the urine sample.",
  pc: "White cells (pus cells) seen in urine, which can point to an infection.",
  pcc: "Whether pus cells were seen clumped together in urine.",
  ba: "Whether bacteria were seen in the urine sample.",
  // kidney: blood
  bgr: "Blood sugar at the time of the test, without fasting.",
  bu: "A waste product that healthy kidneys clear from the blood.",
  sc: "A waste product from muscles that the kidneys filter out.",
  sod: "A salt in your blood that helps balance fluids.",
  pot: "A salt in your blood that helps your nerves and muscles work.",
  hemo: "The protein in red blood cells that carries oxygen.",
  pcv: "How much of your blood is red cells, also called haematocrit.",
  wbcc: "White blood cells, which fight infection.",
  rbcc: "Red blood cells, which carry oxygen.",
  bp: "The lower number of a blood pressure reading.",
  // heart
  trestbps: "The upper number of a blood pressure reading, taken at rest.",
  chol: "Total cholesterol in your blood.",
  fbs: "Whether blood sugar after fasting was above 120 mg/dL.",
  cp: "The kind of chest pain you get, if any.",
  restecg: "The result of a heart tracing (ECG) taken at rest.",
  thalach: "The highest heart rate reached during an exercise test.",
  oldpeak: "A change in the ECG during exercise compared with rest.",
  slope: "The shape of the ECG at the hardest point of the exercise test.",
  exang: "Chest pain that comes on during exercise.",
  ca: "How many main heart arteries showed up on an angiogram (0 to 3).",
  thal: "The result of a thallium scan, which shows blood flow to the heart.",
  // diabetes: the survey's own framing, said plainly
  Income: "In US dollars, as the original US health survey asked it.",
  Education: "Grade 12 means finishing secondary school.",
};

export function plainHelp(f: FeatureSpec): string | undefined {
  return PLAIN[f.name];
}

/**
 * The unit as a person reads it. "cumm" and "cmm" are both cubic millimetres, which is the
 * same as a microlitre, the unit most reports now print. The 0-5 urine codes get "of 5" so
 * a bare "3" is no longer a mystery.
 */
const UNIT_DISPLAY: Record<string, string> = {
  "cells/cumm": "cells/µL",
  "millions/cmm": "million/µL",
};
const OUT_OF_FIVE = new Set(["al", "su"]);

export function displayUnit(f: FeatureSpec): string {
  if (OUT_OF_FIVE.has(f.name)) return "of 5";
  return UNIT_DISPLAY[f.unit] ?? f.unit ?? "";
}

// ---------------------------------------------------------------------------------------
// Optional heart tests
// ---------------------------------------------------------------------------------------

/**
 * Hospital-only heart investigations. Most people have not had them, so the forms offer
 * one "I haven't had these tests" instead of making each field a separate decision.
 */
export const OPTIONAL_GROUPS = new Set(["resting_ecg", "exercise_test", "cardiac_imaging"]);
