/**
 * Typical adult ranges for the lab values the checks use, each with its published source.
 *
 * Every number here was checked against the named source before it was written down
 * (MedlinePlus, Mayo Clinic, the American Heart Association, the CDC). Values whose range
 * could not be confirmed are deliberately absent: potassium, white cell count and blood
 * urea (sources give BUN, which is a different measure). A missing range shows nothing,
 * never a guess.
 *
 * These are general adult ranges. Labs differ a little, and the range printed on a person's
 * own report always takes priority; the screens say so.
 *
 * The kidney check does not ask for sex, so where the source gives separate ranges for men
 * and women both are kept, and the verdict says which group the value fits.
 */

interface Band {
  who?: "men" | "women";
  min?: number;
  /** Upper limit. With `below`, the value must be strictly under it ("below 120"). */
  max?: number;
  below?: boolean;
}

export interface Reference {
  bands: Band[];
  /** The range as a person reads it, units included. */
  text: string;
  source: { name: string; url: string };
}

const MEDLINEPLUS = "MedlinePlus";
const MAYO = "Mayo Clinic";
const MAYO_CBC =
  "https://www.kuh.ku.edu.tr/mayo-clinic-care-network/mayo-clinic-health-information-library/test-procedure/complete-blood-count-cbc";
const AHA = { name: "American Heart Association", url: "https://www.heart.org/bplevels" };

const REFERENCES: Record<string, Reference> = {
  // kidney: urine
  sg: {
    bands: [{ min: 1.005, max: 1.03 }],
    text: "1.005 to 1.030",
    source: { name: MEDLINEPLUS, url: "https://medlineplus.gov/ency/article/003587.htm" },
  },
  // kidney: blood
  bgr: {
    bands: [{ max: 125 }],
    text: "usually 125 mg/dL or lower, depending on when you last ate",
    source: { name: MEDLINEPLUS, url: "https://medlineplus.gov/ency/article/003482.htm" },
  },
  sod: {
    bands: [{ min: 135, max: 145 }],
    text: "135 to 145 mEq/L",
    source: { name: MEDLINEPLUS, url: "https://medlineplus.gov/ency/article/003481.htm" },
  },
  sc: {
    bands: [
      { who: "men", min: 0.74, max: 1.35 },
      { who: "women", min: 0.59, max: 1.04 },
    ],
    text: "men 0.74 to 1.35, women 0.59 to 1.04 mg/dL",
    source: {
      name: MAYO,
      url: "https://www.kuh.ku.edu.tr/mayo-clinic-care-network/mayo-clinic-health-information-library/test-procedure/creatinine-test",
    },
  },
  hemo: {
    bands: [
      { who: "men", min: 13.2, max: 16.6 },
      { who: "women", min: 11.6, max: 15 },
    ],
    text: "men 13.2 to 16.6, women 11.6 to 15 g/dL",
    source: { name: MAYO, url: MAYO_CBC },
  },
  pcv: {
    bands: [
      { who: "men", min: 38.3, max: 48.6 },
      { who: "women", min: 35.5, max: 44.9 },
    ],
    text: "men 38.3 to 48.6%, women 35.5 to 44.9%",
    source: { name: MAYO, url: MAYO_CBC },
  },
  rbcc: {
    bands: [
      { who: "men", min: 4.35, max: 5.65 },
      { who: "women", min: 3.92, max: 5.13 },
    ],
    text: "men 4.35 to 5.65, women 3.92 to 5.13 million/µL",
    source: { name: MAYO, url: MAYO_CBC },
  },
  bp: { bands: [{ max: 80, below: true }], text: "below 80 mm Hg", source: AHA },
  // heart
  trestbps: { bands: [{ max: 120, below: true }], text: "below 120 mm Hg", source: AHA },
  chol: {
    bands: [{ max: 200, below: true }],
    text: "below 200 mg/dL",
    source: {
      name: MEDLINEPLUS,
      url: "https://magazine.medlineplus.gov/multimedia/what-do-my-cholesterol-numbers-mean",
    },
  },
  // diabetes
  BMI: {
    bands: [{ min: 18.5, max: 25, below: true }],
    text: "18.5 to under 25",
    source: { name: "CDC", url: "https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html" },
  },
};

export function referenceFor(feature: string): Reference | undefined {
  return REFERENCES[feature];
}

type Side = "below" | "within" | "above";

function sideOf(b: Band, v: number): Side {
  if (b.min !== undefined && v < b.min) return "below";
  if (b.max !== undefined && (b.below ? v >= b.max : v > b.max)) return "above";
  return "within";
}

export interface Verdict {
  /** "within" is the only calm state; anything else is shown in the attention colour. */
  tone: "within" | "outside" | "mixed";
  label: string;
  /** One or two words for inline use: "typical", "above typical", "low for men". */
  short: string;
}

const WORD: Record<Side, string> = { below: "low", within: "typical", above: "high" };

/** Where a value sits against its reference, in words. */
export function judge(ref: Reference, value: number): Verdict {
  const sides = ref.bands.map((b) => sideOf(b, value));
  if (sides.every((s) => s === "within"))
    return { tone: "within", label: "Within the typical range", short: "typical" };
  if (sides.every((s) => s === "above"))
    return { tone: "outside", label: "Above the typical range", short: "above typical" };
  if (sides.every((s) => s === "below"))
    return { tone: "outside", label: "Below the typical range", short: "below typical" };
  // Sex-specific bands that disagree: say which group it fits.
  const parts = ref.bands.map((b, i) => `${WORD[sides[i]]} for ${b.who ?? "adults"}`);
  const label = parts.join(", ");
  const off = ref.bands
    .map((b, i) => (sides[i] === "within" ? "" : `${WORD[sides[i]]} for ${b.who ?? "adults"}`))
    .filter(Boolean)
    .join(", ");
  return { tone: "mixed", label: label.charAt(0).toUpperCase() + label.slice(1), short: off };
}
