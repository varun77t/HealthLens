import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Disclosure, ErrorBox, PageHead, Spinner, TextField } from "../components/Chrome";
import { FactorList, ResultCard } from "../components/ResultParts";
import { formatValue } from "../lib/intake";
import { displayUnit } from "../lib/plain";
import * as routes from "../lib/routes";
import type { AnalysisDetail, Disease, FeatureSpec, SchemaResponse } from "../types";

const MODULE_NAMES: Record<Disease, string> = {
  heart: "Heart check",
  kidney: "Kidney check",
  diabetes: "Blood sugar check",
};

/**
 * One saved analysis, rendered from the stored record.
 *
 * Nothing on this page is recomputed: every figure is the one produced at the time, so the
 * entry reads the same however long ago it was saved.
 */
export default function HistoryDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();

  const [item, setItem] = useState<AnalysisDetail | null>(null);
  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [renaming, setRenaming] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [label, setLabel] = useState("");

  useEffect(() => {
    setError(null);
    api.analyses
      .get(id)
      .then((got) => {
        setItem(got);
        setLabel(got.label ?? "");
        return api.schema(got.disease).then(setSchema);
      })
      .catch((e) => setError(e.message));
  }, [id]);

  if (error) return <ErrorBox error={error} />;
  if (!item || !schema) return <Spinner label="Loading…" />;

  const featureOf = (name: string): FeatureSpec | undefined =>
    schema.features.find((f) => f.name === name);
  const labelOf = (name: string) => featureOf(name)?.label ?? name;

  // A saved record can name a feature the current schema no longer has — that is the whole
  // point of pinning the model version. Render the stored number rather than crashing on a
  // lookup that legitimately fails.
  const show = (name: string, value: number | null): string => {
    const spec = featureOf(name);
    if (!spec) return value === null ? "—" : String(value);
    return formatValue(spec, value);
  };
  const unitOf = (name: string) => {
    const spec = featureOf(name);
    const unit = spec ? displayUnit(spec) : "";
    return unit ? ` ${unit}` : "";
  };

  const contributions = item.explanation?.contributions ?? [];
  const provided = Object.entries(item.features).filter(([, v]) => v !== null);

  async function rename() {
    try {
      setItem(await api.analyses.rename(id, label.trim() || null));
      setRenaming(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not rename this entry.");
    }
  }

  async function remove() {
    try {
      await api.analyses.remove(id);
      nav(routes.history, { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete this entry.");
    }
  }

  return (
    <>
      <PageHead
        eyebrow={MODULE_NAMES[item.disease] ?? "Saved analysis"}
        title={item.label || "Saved analysis"}
        lead={new Date(item.created_at).toLocaleString(undefined, {
          dateStyle: "full",
          timeStyle: "short",
        })}
        back={{ to: routes.history, label: "All saved analyses" }}
      />

      <ResultCard
        bandLabel={item.band_label}
        probability={item.probability}
        sourceDocument={item.source_document}
      />

      {contributions.length > 0 && (
        <section className="mt-12">
          <h2 className="display text-[1.9rem] sm:text-[2.4rem]">
            Here's what <em>stood out.</em>
          </h2>
          <p className="mt-2 max-w-prose text-sm text-muted">
            The details that moved your estimate the most.
          </p>
          <FactorList contributions={contributions} featureOf={featureOf} />
        </section>
      )}

      {item.imputed_features.length > 0 && (
        <p className="mt-8 max-w-prose text-sm text-body">
          Not included: {listOf(item.imputed_features.map((n) => labelOf(n).toLowerCase()))}.
        </p>
      )}

      <div className="mt-12 flex flex-wrap items-center gap-3 border-t border-line pt-8">
        <Link to={routes.start(item.disease)} className="btn-primary">
          Run a new assessment
        </Link>
        <button className="btn-secondary" onClick={() => setRenaming((v) => !v)}>
          {renaming ? "Cancel" : "Rename"}
        </button>
        {confirmingDelete ? (
          <span className="flex flex-wrap items-center gap-2 rounded-lg border border-caution-line bg-caution-soft px-3 py-1.5 text-sm text-body">
            Delete this entry? This can't be undone.
            <button className="btn px-3 py-1.5 font-semibold text-caution hover:underline" onClick={remove}>
              Delete
            </button>
            <button className="btn-quiet px-2 py-1.5" onClick={() => setConfirmingDelete(false)}>
              Keep it
            </button>
          </span>
        ) : (
          <button
            className="btn px-3 py-1.5 text-caution hover:underline"
            onClick={() => setConfirmingDelete(true)}
          >
            Delete this entry
          </button>
        )}
      </div>

      {renaming && (
        <div className="mt-6 max-w-sm space-y-4">
          <TextField label="Name" value={label} onChange={setLabel} autoFocus />
          <button className="btn-primary" onClick={rename}>
            Save name
          </button>
        </div>
      )}

      <div className="mt-12">
        <Disclosure summary="The details you gave">
          <dl className="text-sm">
            {provided.map(([name, value]) => (
              <div key={name} className="flex justify-between gap-4 border-b border-hairline py-1.5">
                <dt className="text-muted">{labelOf(name)}</dt>
                <dd className="text-ink">
                  {show(name, value)}
                  {unitOf(name)}
                </dd>
              </div>
            ))}
          </dl>
        </Disclosure>
      </div>
    </>
  );
}

/** "a", "a and b", "a, b and c". */
function listOf(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
