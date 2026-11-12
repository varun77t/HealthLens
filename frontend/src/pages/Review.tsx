import { Fragment, useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { ErrorBox, Note, PageHead } from "../components/Chrome";
import { FieldInput } from "../components/FieldInput";
import { RANGES_NOTE, RangeTag } from "../components/ReferenceRange";
import { SourcePopout } from "../components/SourcePopout";
import { byGroup, formatValue, outOfObservedRange, toPayload } from "../lib/intake";
import { displayUnit, OPTIONAL_GROUPS, plainHelp } from "../lib/plain";
import { useSession } from "../state";
import type { Disease, ExtractedField, FeatureSpec, FieldState } from "../types";

/**
 * The verification step. Nothing is predicted until every field has been settled.
 *
 * Anything that still needs a value is listed first, in its own panel, with "Add value" and
 * "I don't have this" on each item, so nobody has to hunt for it among the found values.
 * The Analyze button is always shown, disabled with the reason, instead of appearing only
 * once everything is done.
 *
 * Grouped the way the information physically arrives (patient details, blood tests, urine
 * tests) rather than by model importance, because this screen is read against a document.
 * A field that is merely untouched blocks the run: leaving it blank and saying you don't
 * have it both reach the model as missing, but only one of them is a decision a person made.
 */
export default function Review() {
  const { disease } = useParams<{ disease: Disease }>();
  const nav = useNavigate();
  const session = useSession();
  const location = useLocation();
  // The result page's "Add these values" lands here with the first missing field open.
  const [editing, setEditing] = useState<string | null>(
    (location.state as { edit?: string } | null)?.edit ?? null,
  );
  // Fields that needed a value when the page opened. Fixed for the visit, so an item does
  // not vanish from the list on the first keystroke; it shows as added or skipped instead.
  const [pending] = useState<string[]>(() =>
    (session.schema?.features ?? [])
      .filter((f) => (session.values[f.name]?.status ?? "blank") === "blank")
      .map((f) => f.name),
  );
  const [adding, setAdding] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const schema = session.schema;
  const values = session.values;
  const extraction = session.extraction;

  const groups = useMemo(
    () => (schema ? byGroup(schema) : new Map<string, FeatureSpec[]>()),
    [schema],
  );
  const extractedByName = useMemo(
    () => new Map((extraction?.fields ?? []).map((f) => [f.name, f])),
    [extraction],
  );

  useEffect(() => {
    const first = (location.state as { edit?: string } | null)?.edit;
    if (first) document.getElementById(`row-${first}`)?.scrollIntoView({ block: "center" });
  }, [location.state]);

  if (!schema || !disease || session.disease !== disease) {
    nav(`/app/${disease ?? ""}`, { replace: true });
    return null;
  }

  const unsettled = schema.features.filter(
    (f) => (values[f.name]?.status ?? "blank") === "blank",
  );
  const fromDocument = Boolean(extraction);

  const update = (name: string, next: FieldState) =>
    session.setValues({ ...values, [name]: next });

  const markUnavailable = (names: string[]) => {
    const next = { ...values };
    for (const n of names) next[n] = { value: null, status: "unavailable" };
    session.setValues(next);
  };
  const toggleUnavailable = (f: FeatureSpec) => {
    const state = values[f.name] ?? { value: null, status: "blank" };
    update(
      f.name,
      state.status === "unavailable"
        ? { value: null, status: "blank" }
        : { value: null, status: "unavailable" },
    );
  };

  const featureByName = new Map(schema.features.map((f) => [f.name, f]));
  const pendingFields = pending.map((n) => featureByName.get(n)).filter(Boolean) as FeatureSpec[];
  const stillBlank = (f: FeatureSpec) => (values[f.name]?.status ?? "blank") === "blank";
  const optionalPending = pendingFields.filter((f) => OPTIONAL_GROUPS.has(f.group));
  const otherPending = pendingFields.filter((f) => !OPTIONAL_GROUPS.has(f.group));

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const prediction = await api.predict(disease, toPayload(values));
      session.setPrediction(prediction);
      session.setConfirmed(true);
      nav(`/app/${disease}/result`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHead
        title={
          fromDocument ? (
            <>
              We found <em>your information.</em>
            </>
          ) : (
            <>
              Review <em>your information.</em>
            </>
          )
        }
        display
        lead="Check these against your report before we continue."
        back={{
          to: fromDocument ? `/app/${disease}` : `/app/${disease}/enter`,
          label: fromDocument ? "Upload a different report" : "Back to the form",
        }}
      />

      {extraction && extraction.source !== "pdf_text" && (
        <div className="mb-8">
          <Note>
            <p>
              Read{" "}
              <span className="font-medium text-ink">
                {extraction.fields.filter((f) => f.value !== null).length}
              </span>{" "}
              of {extraction.n_expected} pieces of information from your{" "}
              {extraction.source === "image" ? "photo" : "scan"},{" "}
              <span className="font-medium text-ink">{session.sourceDocument}</span>
              {extraction.n_missing > 0 && <> · {extraction.n_missing} not found</>}.
            </p>
            <p className="mt-1.5 text-xs text-muted">
              Text recognition can misread a character, so every value is marked{" "}
              <span className="font-medium text-attention">Please verify</span>. Check each one
              against your report and edit any that differ. Anything not found is left blank
              rather than guessed.
            </p>
          </Note>
        </div>
      )}

      {extraction && extraction.source === "pdf_text" && (
        <div className="mb-8">
          <Note>
            <p>
              Read <span className="font-medium text-ink">{extraction.n_found}</span> of{" "}
              {extraction.n_expected} pieces of information from{" "}
              <span className="font-medium text-ink">{session.sourceDocument}</span>
              {extraction.n_missing > 0 && (
                <>
                  {" "}
                  · {extraction.n_missing} not found in the document
                </>
              )}
              {extraction.n_needs_review > 0 && (
                <>
                  {" "}
                  · {extraction.n_needs_review} to check
                </>
              )}
              .
            </p>
            <p className="mt-1.5 text-xs text-muted">
              Anything not found is left blank rather than guessed.
            </p>
          </Note>
        </div>
      )}

      {error && (
        <div className="mb-8">
          <ErrorBox error={error} />
        </div>
      )}

      {pendingFields.length > 0 && (
        <section className="mb-8 overflow-hidden rounded-xl border border-attention-line bg-attention-soft">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-attention-line px-6 py-4">
            <h2 className="text-sm font-semibold text-ink">
              {unsettled.length > 0
                ? `${unsettled.length} ${unsettled.length === 1 ? "item needs" : "items need"} a value`
                : "All set"}
            </h2>
            <p className="text-xs text-body">Add each one, or say you don't have it.</p>
          </div>

          {otherPending.length > 0 && (
            <ul className="divide-y divide-attention-line">
              {otherPending.map((f) => (
                <PendingRow
                  key={f.name}
                  feature={f}
                  state={values[f.name] ?? { value: null, status: "blank" }}
                  open={adding === f.name}
                  onAdd={() => {
                    setEditing(null);
                    setAdding(adding === f.name ? null : f.name);
                  }}
                  onSkip={() => toggleUnavailable(f)}
                  onChange={(next) => update(f.name, next)}
                  onDone={() => setAdding(null)}
                />
              ))}
            </ul>
          )}

          {optionalPending.length > 0 && (
            <div className="border-t border-attention-line px-6 py-4">
              <p className="text-sm font-medium text-ink">Hospital heart tests</p>
              <p className="mt-1 text-sm text-body">
                {optionalPending.map((f) => f.label).join(", ")}. Most people haven't had these.
              </p>
              {optionalPending.some(stillBlank) ? (
                <div className="mt-3 flex flex-wrap gap-2">
                  <button
                    className="btn-secondary py-2 text-xs"
                    onClick={() => markUnavailable(optionalPending.filter(stillBlank).map((f) => f.name))}
                  >
                    I haven't had these tests
                  </button>
                  <span className="self-center text-xs text-muted">
                    or add the results using Edit below.
                  </span>
                </div>
              ) : (
                <p className="mt-2 text-xs font-medium text-steady">Done</p>
              )}
            </div>
          )}

          {otherPending.filter(stillBlank).length > 1 && (
            <div className="border-t border-attention-line px-6 py-3">
              <button
                className="btn-quiet -ml-3 text-xs"
                onClick={() => markUnavailable(otherPending.filter(stillBlank).map((f) => f.name))}
              >
                I don't have any of the remaining ones
              </button>
            </div>
          )}
        </section>
      )}

      <div className="space-y-4">
        {schema.groups.map((g) => {
          const fields = groups.get(g.id) ?? [];
          if (!fields.length) return null;
          return (
            <section key={g.id} className="surface overflow-hidden">
              <h2 className="border-b border-line px-6 py-4 text-sm font-semibold text-ink">
                {g.label}
              </h2>
              <dl className="divide-y divide-hairline">
                {fields.map((f) => (
                  <Fragment key={f.name}>
                    <ValueRow
                      feature={f}
                      state={values[f.name] ?? { value: null, status: "blank" }}
                      extracted={extractedByName.get(f.name)}
                      open={editing === f.name}
                      onToggle={() => {
                        setAdding(null);
                        setEditing(editing === f.name ? null : f.name);
                      }}
                    />
                    {editing === f.name && (
                      <div className="bg-hairline px-6 py-4">
                        <FieldInput
                          feature={f}
                          state={values[f.name] ?? { value: null, status: "blank" }}
                          onChange={(next) => update(f.name, next)}
                          compact
                          showUnavailableToggle={false}
                        />
                        <div className="mt-4 flex flex-wrap gap-2">
                          <button
                            className="btn-primary py-2 text-xs"
                            onClick={() => setEditing(null)}
                          >
                            Done
                          </button>
                          <button
                            className="btn-secondary py-2 text-xs"
                            onClick={() => toggleUnavailable(f)}
                          >
                            {values[f.name]?.status === "unavailable"
                              ? "I do have this"
                              : "I don't have this"}
                          </button>
                        </div>
                      </div>
                    )}
                  </Fragment>
                ))}
              </dl>
            </section>
          );
        })}
      </div>

      <p className="mt-6 max-w-prose text-xs text-muted">{RANGES_NOTE}</p>

      <div className="mt-8 flex flex-col items-start gap-3 border-t border-line pt-8 sm:flex-row sm:items-center">
        <button className="btn-primary" disabled={busy || unsettled.length > 0} onClick={run}>
          {busy ? "Analyzing…" : "Everything looks correct — Analyze →"}
        </button>
        {unsettled.length > 0 && (
          <p className="text-sm text-muted">
            Add or skip the {unsettled.length === 1 ? "item" : `${unsettled.length} items`} at the
            top first.
          </p>
        )}
      </div>
    </div>
  );
}

function ValueRow({
  feature,
  state,
  extracted,
  open,
  onToggle,
}: {
  feature: FeatureSpec;
  state: FieldState;
  extracted?: ExtractedField;
  open: boolean;
  onToggle: () => void;
}) {
  const outOfRange = outOfObservedRange(feature, state.value);
  const status = statusOf(state, outOfRange);

  // Phones: the label gets its own line, with value, status and actions on the line below.
  // Wider screens: one row, with the status and actions in fixed columns so they align.
  return (
    <div
      id={`row-${feature.name}`}
      className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1.5 px-5 py-3.5 sm:flex sm:px-6"
    >
      <dt className="col-span-2 text-sm text-body sm:min-w-0 sm:flex-1" title={plainHelp(feature)}>
        {feature.label}
      </dt>

      <dd className="tnum min-w-0 text-sm font-medium text-ink">
        {state.status === "blank" ? (
          <span className="font-normal text-faint">—</span>
        ) : state.status === "unavailable" ? (
          <span className="font-normal text-muted">Not available</span>
        ) : (
          <>
            {formatValue(feature, state.value)}
            {displayUnit(feature) && state.value !== null && (
              <span className="ml-1 text-xs font-normal text-muted">{displayUnit(feature)}</span>
            )}
            <RangeTag feature={feature.name} value={state.value} />
          </>
        )}
      </dd>

      <div className="flex items-center justify-end gap-4">
        <span
          className={`inline-flex items-center gap-1.5 whitespace-nowrap text-xs font-medium sm:w-28 ${status.className}`}
        >
          <StatusIcon kind={status.icon} />
          {status.label}
        </span>

        <div className="flex items-center justify-end gap-3 sm:w-24">
          {extracted?.page && state.value !== null && (
            <SourcePopout page={extracted.page} rawText={extracted.raw_text} note={extracted.note} />
          )}
          {!open && (
            <button
              className="text-xs font-medium text-accent underline-offset-4 hover:underline"
              onClick={onToggle}
            >
              Edit
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function PendingRow({
  feature,
  state,
  open,
  onAdd,
  onSkip,
  onChange,
  onDone,
}: {
  feature: FeatureSpec;
  state: FieldState;
  open: boolean;
  onAdd: () => void;
  onSkip: () => void;
  onChange: (next: FieldState) => void;
  onDone: () => void;
}) {
  const settled = state.status !== "blank";
  const help = plainHelp(feature);
  const unit = displayUnit(feature);

  return (
    <li className="px-6 py-3.5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-ink">{feature.label}</p>
          {help && <p className="mt-0.5 text-xs text-body">{help}</p>}
        </div>
        {settled && !open ? (
          <span className="flex items-center gap-3 text-xs">
            <span className={state.status === "unavailable" ? "text-muted" : "font-medium text-steady"}>
              {state.status === "unavailable"
                ? "Skipped"
                : `Added: ${formatValue(feature, state.value)}${unit ? ` ${unit}` : ""}`}
            </span>
            <button className="text-accent underline-offset-4 hover:underline" onClick={onAdd}>
              Change
            </button>
          </span>
        ) : (
          !open && (
            <span className="flex gap-2">
              <button className="btn-secondary py-1.5 text-xs" onClick={onAdd}>
                Add value
              </button>
              <button className="btn-quiet py-1.5 text-xs" onClick={onSkip}>
                I don't have this
              </button>
            </span>
          )
        )}
      </div>
      {open && (
        <div className="mt-3 rounded-lg bg-field p-4">
          <FieldInput feature={feature} state={state} onChange={onChange} compact showUnavailableToggle={false} />
          <div className="mt-4 flex flex-wrap gap-2">
            <button className="btn-primary py-2 text-xs" onClick={onDone}>
              Done
            </button>
            <button
              className="btn-secondary py-2 text-xs"
              onClick={() => {
                onSkip();
                onDone();
              }}
            >
              I don't have this
            </button>
          </div>
        </div>
      )}
    </li>
  );
}

type IconKind = "check" | "alert" | "dash";

function statusOf(
  state: FieldState,
  outOfRange: boolean,
): { label: string; className: string; icon: IconKind } {
  if (state.status === "blank") return { label: "Needs a value", className: "text-attention", icon: "alert" };
  if (state.status === "flagged") return { label: "Please verify", className: "text-attention", icon: "alert" };
  if (outOfRange) return { label: "Check units", className: "text-caution", icon: "alert" };
  if (state.status === "unavailable") return { label: "Skipped", className: "text-muted", icon: "dash" };
  if (state.status === "extracted") return { label: "Found", className: "text-steady", icon: "check" };
  return { label: "Confirmed", className: "text-steady", icon: "check" };
}

/** Shape as well as colour, so the states stay distinct for anyone who can't tell the hues apart. */
function StatusIcon({ kind }: { kind: IconKind }) {
  const common = {
    width: 14,
    height: 14,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 2.2,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true,
  };
  if (kind === "check")
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="9" />
        <path d="m8.2 12.3 2.6 2.6 5-5.4" />
      </svg>
    );
  if (kind === "alert")
    return (
      <svg {...common}>
        <path d="M12 3.8 21.2 19.5H2.8Z" />
        <path d="M12 10v4.2M12 17h.01" />
      </svg>
    );
  return (
    <svg {...common}>
      <circle cx="12" cy="12" r="9" />
      <path d="M8 12h8" />
    </svg>
  );
}
