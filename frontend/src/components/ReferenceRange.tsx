import { judge, referenceFor } from "../lib/ranges";

/**
 * A one-word range tag after a lab value: "typical", "above typical", "low for men".
 *
 * Kept to a word so a list of values stays a list, not a wall of text. The full range and
 * its source are on hover (`title`), and the source names are listed once in the footnote
 * under the list. Renders nothing when there is no confirmed range for the field.
 */
export function RangeTag({ feature, value }: { feature: string; value: number | null }) {
  const ref = referenceFor(feature);
  if (!ref || value === null) return null;
  const verdict = judge(ref, value);
  const tone = verdict.tone === "within" ? "text-steady" : "text-attention";

  return (
    <span
      className={`ml-2 whitespace-nowrap text-xs font-medium ${tone}`}
      title={`Typical range: ${ref.text} (${ref.source.name})`}
    >
      {verdict.short}
    </span>
  );
}

/** The single footnote under any list showing range tags. */
export const RANGES_NOTE =
  "Typical ranges are for adults and vary a little between labs; if your report prints its own range, go by that. Sources: MedlinePlus, Mayo Clinic, American Heart Association, CDC.";
