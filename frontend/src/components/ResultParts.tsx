import { formatValue } from "../lib/intake";
import { RANGES_NOTE, RangeTag } from "./ReferenceRange";
import { asBand, BAND_TONE, displayUnit, formatRisk, NEXT_STEP } from "../lib/plain";
import type { Contribution, FeatureSpec } from "../types";

/**
 * The result card and the "what stood out" list, shared by the live result and a saved
 * analysis so the two can never drift apart again.
 *
 * The level is the headline and carries its own colour (amber for high, green for low), and
 * the next line says what to do about it. The percentage is rounded and secondary.
 */
export function ResultCard({
  bandLabel,
  probability,
  sourceDocument,
}: {
  bandLabel: string;
  probability: number;
  sourceDocument?: string | null;
}) {
  const band = asBand(bandLabel);
  const tone = BAND_TONE[band];

  return (
    <section className="surface rounded-2xl p-8">
      <p className="eyebrow flex items-center gap-2 text-muted">
        <span aria-hidden className={`h-2 w-2 rounded-full ${tone.dot}`} />
        Estimated risk
      </p>
      <p
        className={`display mt-3 text-[3.6rem] capitalize leading-none sm:text-[5rem] ${tone.text}`}
      >
        {bandLabel}
      </p>
      <p className="tnum mt-4 text-lg text-body">{formatRisk(probability)} estimated risk</p>
      <p className="mt-3 max-w-prose text-base font-medium text-ink">{NEXT_STEP[band]}</p>
      <p className="mt-6 max-w-prose border-t border-line/60 pt-5 text-sm text-body">
        An estimate from the details you gave, not a diagnosis. If you're worried about your
        health, talk to a doctor.
      </p>
      {sourceDocument && <p className="mt-3 text-xs text-muted">From {sourceDocument}</p>}
    </section>
  );
}

export function FactorList({
  contributions,
  featureOf,
  limit = 6,
}: {
  contributions: Contribution[];
  featureOf: (name: string) => FeatureSpec | undefined;
  limit?: number;
}) {
  // A ruled list, one line per detail: name, value, a one-word range tag, and which way it
  // moved the estimate. No cards and no extra sentences; the explanations live in the form.
  return (
    <>
      <ul className="mt-6 border-t border-line">
        {contributions.slice(0, limit).map((c) => (
          <Factor key={c.feature} contribution={c} feature={featureOf(c.feature)} />
        ))}
      </ul>
      <p className="mt-4 max-w-prose text-xs text-muted">{RANGES_NOTE}</p>
    </>
  );
}

function Factor({ contribution, feature }: { contribution: Contribution; feature?: FeatureSpec }) {
  const up = contribution.contribution >= 0;
  const label = feature?.label ?? contribution.feature;
  const unit = feature ? displayUnit(feature) : "";
  const shown =
    contribution.value === null
      ? "not given"
      : feature
        ? `${formatValue(feature, contribution.value)}${unit ? ` ${unit}` : ""}`
        : String(contribution.value);

  return (
    <li className="grid grid-cols-[2rem_minmax(0,1fr)_auto] items-center gap-4 border-b border-line px-1 py-4">
      <span
        aria-hidden
        className="flex h-8 w-8 items-center justify-center rounded-full bg-accent-soft text-sm font-semibold text-ink"
      >
        {up ? "↑" : "↓"}
      </span>
      <span className="min-w-0 text-[0.95rem]">
        <span className="font-medium text-ink">{label}</span>
        <span className="tnum ml-2 text-muted">{shown}</span>
        <RangeTag feature={contribution.feature} value={contribution.value} />
      </span>
      <span className="whitespace-nowrap text-sm text-muted">{up ? "raised it" : "lowered it"}</span>
    </li>
  );
}
