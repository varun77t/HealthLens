import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { ErrorBox, PageHead, Spinner } from "../components/Chrome";
import { asBand, BAND_TONE, formatRisk } from "../lib/plain";
import { start } from "../lib/routes";
import type {
  Disease,
  HeadsUp,
  KnownValue,
  OutlookCard,
  OutlookInput,
  PictureResponse,
  ProfileField,
  ProfileResponse,
  ProfileValues,
} from "../types";

/**
 * The Health Picture: the three saved results side by side, then two levels of looking ahead.
 *
 * Level 1 (heads-ups) is fixed rules plus published facts, each with its source. Level 2 is
 * two published risk equations (PREVENT for the heart, CKD-PC for the kidneys), run only when
 * every input they need is known. Neither is one of our models: the server says where each
 * number comes from, and this page shows it. Nothing here adds the three checks together.
 */

const CHECKS: { disease: Disease; name: string }[] = [
  { disease: "diabetes", name: "Blood sugar" },
  { disease: "kidney", name: "Kidneys" },
  { disease: "heart", name: "Heart" },
];

const ORGAN_ART: Record<"heart" | "kidneys", ReactNode> = {
  heart: (
    <>
      <path d="M48 80S14 60 14 36a17 17 0 0 1 34-6 17 17 0 0 1 34 6c0 24-34 44-34 44Z" />
      <path d="M18 46h16l6-10 9 20 6-10h23" />
    </>
  ),
  kidneys: (
    <>
      <path d="M60 14c-14 0-26 14-26 32s12 32 26 32c9 0 14-6 14-13 0-7-6-10-6-17s6-10 6-17c0-7-5-17-14-17Z" />
      <path d="M47 46H34c-8 0-12 6-12 13v23" />
    </>
  ),
};

function Organ({ organ, className }: { organ: "heart" | "kidneys"; className: string }) {
  return (
    <svg
      viewBox="0 0 96 96"
      aria-hidden
      className={className}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {ORGAN_ART[organ]}
    </svg>
  );
}

export default function Picture() {
  const [picture, setPicture] = useState<PictureResponse | null>(null);
  const [profile, setProfile] = useState<ProfileResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [focusField, setFocusField] = useState<ProfileField | null>(null);
  const profileRef = useRef<HTMLElement>(null);

  const load = () => {
    setError(null);
    Promise.all([api.picture(), api.profile()])
      .then(([p, pr]) => {
        setPicture(p);
        setProfile(pr);
      })
      .catch((e) => setError(e.message));
  };
  useEffect(load, []);

  const needed = useMemo(() => {
    const s = new Set<ProfileField>();
    picture?.outlook.forEach((c) => c.missing?.forEach((m) => s.add(m.field)));
    return s;
  }, [picture]);

  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!picture || !profile) return <Spinner label="Putting your picture together…" />;

  const addValues = (fields: ProfileField[]) => {
    setFocusField(fields[0] ?? null);
    profileRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div>
      <div className="rise">
        <PageHead
          display
          eyebrow="Your health picture"
          title={
            <>
              Three checks, <em>one picture.</em>
            </>
          }
          back={{ to: "/app", label: "Home" }}
        />
      </div>

      <Summary checks={picture.checks} />

      <section className="mt-16 border-t border-line pt-14" aria-labelledby="level1">
        <p className="eyebrow mb-3">Level 1 · Heads-up</p>
        <h2 id="level1" className="display text-[2.1rem] text-ink sm:text-[2.6rem]">
          Worth keeping an eye on.
        </h2>
        <HeadsUps items={picture.heads_ups} />
      </section>

      <section className="mt-16 border-t border-line pt-14" aria-labelledby="level2">
        <p className="eyebrow mb-3">Level 2 · Looking ahead</p>
        <h2 id="level2" className="display text-[2.1rem] text-ink sm:text-[2.6rem]">
          Your next few years.
        </h2>
        <div className="mt-8 grid gap-5 md:grid-cols-2">
          {picture.outlook.map((c) => (
            <Outlook key={c.organ} card={c} onAdd={addValues} />
          ))}
        </div>
        <p className="mt-5 max-w-prose text-xs text-muted">
          These come from published equations built on long-term studies of large groups of
          people, not from the checks above. They're estimates, not a diagnosis.
        </p>
      </section>

      <section
        ref={profileRef}
        className="mt-16 scroll-mt-24 border-t border-line pt-14"
        aria-labelledby="profile"
      >
        <p className="eyebrow mb-3">Your health profile</p>
        <h2 id="profile" className="display text-[2.1rem] text-ink sm:text-[2.6rem]">
          A few more details.
        </h2>
        <p className="mt-3 max-w-prose text-sm text-body">
          Only what the estimates need and your checks don't already have. Saved to your
          account; leave anything you don't know.
        </p>
        <ProfileForm
          profile={profile}
          needed={needed}
          focusField={focusField}
          onSaved={(pr) => {
            setProfile(pr);
            setFocusField(null);
            api.picture().then(setPicture).catch((e) => setError(e.message));
          }}
        />
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------------------

function Summary({ checks }: { checks: PictureResponse["checks"] }) {
  return (
    <section className="surface rise rounded-2xl p-6 sm:p-8" aria-label="Your three results">
      <ol className="grid gap-0 sm:grid-cols-3">
        {CHECKS.map(({ disease, name }, i) => {
          const c = checks[disease];
          const band = c ? asBand(c.band) : null;
          return (
            <li
              key={disease}
              className={`flex items-baseline gap-3 py-3 sm:block sm:py-1 ${
                i ? "border-t border-line sm:border-l sm:border-t-0 sm:pl-6" : ""
              }`}
            >
              <span className="min-w-[6.5rem] text-sm text-muted">{name}</span>
              {c && band ? (
                <>
                  <span
                    className={`display block text-[2.2rem] capitalize leading-tight sm:text-[2.9rem] ${BAND_TONE[band].text}`}
                  >
                    {c.band}
                  </span>
                  <span className="tnum ml-auto text-sm text-body sm:ml-0">
                    {formatRisk(c.probability)}
                  </span>
                </>
              ) : (
                <Link to={start(disease)} className="btn-link ml-auto sm:ml-0 sm:mt-3">
                  Do this check →
                </Link>
              )}
            </li>
          );
        })}
      </ol>
      <p className="mt-5 border-t border-line pt-4 text-xs text-body">
        Your latest saved result for each check. Three separate estimates, never added together.
      </p>
    </section>
  );
}

// ---------------------------------------------------------------------------------------
// Level 1
// ---------------------------------------------------------------------------------------

function HeadsUps({ items }: { items: HeadsUp[] }) {
  if (!items.length) {
    return (
      <p className="mt-8 max-w-prose border-y border-line py-6 text-base text-body">
        Nothing in your saved results points somewhere else to look. Regular check-ups are still
        a good idea.
      </p>
    );
  }
  return (
    <>
      <ul className="mt-8 border-t border-line">
        {items.map((h) => (
          <li
            key={h.organ}
            className="grid gap-4 border-b border-line px-1 py-8 sm:grid-cols-[4.5rem_minmax(0,1fr)] sm:gap-6"
          >
            <Organ organ={h.organ} className="h-12 w-12 text-ink sm:h-16 sm:w-16" />
            <div className="min-w-0">
              <h3 className="display text-[1.7rem] text-ink sm:text-[2rem]">
                Your {h.organ}
              </h3>
              <ul className="mt-3 flex flex-wrap gap-1.5">
                {h.because.map((b) => (
                  <li
                    key={b}
                    className="inline-flex items-center gap-1.5 rounded-full bg-attention-soft px-3 py-1 text-xs text-ink"
                  >
                    <span aria-hidden className="h-1.5 w-1.5 rounded-full bg-attention" />
                    {b}
                  </li>
                ))}
              </ul>
              <p className="mt-4 max-w-prose text-base text-ink">{h.fact}</p>
              <p className="mt-3 grid max-w-prose grid-cols-[auto_minmax(0,1fr)] items-baseline gap-3 text-sm text-body">
                <span className="eyebrow">Ask about</span>
                <span>{h.ask}</span>
              </p>
              <p className="mt-3 text-xs text-muted">
                {h.sources.length > 1 ? "Sources: " : "Source: "}
                {h.sources.map((s, i) => (
                  <span key={s.url}>
                    {i ? " · " : ""}
                    <a
                      href={s.url}
                      target="_blank"
                      rel="noreferrer"
                      className="underline decoration-line underline-offset-2 hover:text-ink"
                    >
                      {s.name}
                    </a>
                  </span>
                ))}
              </p>
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-4 text-xs text-muted">Shown because of your results, not a diagnosis.</p>
    </>
  );
}

// ---------------------------------------------------------------------------------------
// Level 2
// ---------------------------------------------------------------------------------------

function showValue(i: OutlookInput): string {
  if (i.key === "female") return i.value ? "Female" : "Male";
  if (typeof i.value === "boolean") return i.value ? "Yes" : "No";
  if (typeof i.value === "number") {
    if (i.key === "egfr") return String(Math.round(i.value));
    return String(Math.round(i.value * 10) / 10);
  }
  return String(i.value);
}

function Outlook({ card, onAdd }: { card: OutlookCard; onAdd: (f: ProfileField[]) => void }) {
  const title = card.organ === "kidneys" ? "Kidneys" : "Heart";
  return (
    <article className="flex flex-col rounded-2xl border border-line p-6 sm:p-7">
      <div className="flex items-center gap-3">
        <Organ organ={card.organ} className="h-9 w-9 text-ink" />
        <div>
          <h3 className="text-[0.95rem] font-semibold text-ink">{title}</h3>
          <p className="text-xs text-muted">Next {card.years} years</p>
        </div>
      </div>

      {card.state === "ready" && card.probability !== undefined && (
        <>
          <p className="display tnum mt-6 text-[3.6rem] leading-none text-attention sm:text-[4.4rem]">
            {formatRisk(card.probability)}
          </p>
          <p className="mt-2 text-[0.95rem] text-ink">{card.measures}</p>
        </>
      )}

      {card.state === "missing" && (
        <>
          <p className="mt-6 text-[0.95rem] text-ink">
            Add {card.missing!.length} more {card.missing!.length === 1 ? "value" : "values"} to
            see this.
          </p>
          <ul className="mt-3 flex flex-wrap gap-1.5">
            {card.missing!.map((m) => (
              <li
                key={m.field}
                className="rounded-full border border-dashed border-line px-3 py-1 text-xs text-ink"
              >
                <span className="font-semibold text-attention">+</span> {m.label}
              </li>
            ))}
          </ul>
          <button
            className="btn-primary mt-5 self-start"
            onClick={() => onAdd(card.missing!.map((m) => m.field))}
          >
            Add these values
          </button>
        </>
      )}

      {(card.state === "not_applicable" || card.state === "pending") && (
        <p className="mt-6 text-[0.95rem] text-ink">{card.reason}</p>
      )}

      {card.inputs && card.inputs.length > 0 && card.state !== "missing" && (
        <div className="mt-6 border-t border-line pt-4">
          <p className="eyebrow mb-2">Using</p>
          <ul className="flex flex-wrap gap-1.5">
            {card.inputs.map((i) => (
              <li
                key={i.key}
                title={`Source: ${i.source}`}
                className="rounded-full border border-line px-3 py-1 text-xs text-body"
              >
                {i.label}: <span className="tnum font-medium text-ink">{showValue(i)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <p className="mt-auto pt-5 text-xs text-muted">
        <a
          href={card.url}
          target="_blank"
          rel="noreferrer"
          className="underline decoration-line underline-offset-2 hover:text-ink"
        >
          {card.equation}
        </a>
      </p>
    </article>
  );
}

// ---------------------------------------------------------------------------------------
// Profile form
// ---------------------------------------------------------------------------------------

type FieldDef = {
  key: ProfileField;
  label: string;
  kind: "number" | "yesno" | "choice";
  unit?: string;
  help?: string;
  step?: string;
  options?: [string, string][];
  known?: string; // key in known_from_checks
  showIf?: (v: Draft) => boolean;
};

const GROUPS: { title: string; fields: FieldDef[] }[] = [
  {
    title: "About you",
    fields: [
      { key: "age", label: "Age", kind: "number", unit: "years", known: "age" },
      { key: "sex", label: "Sex", kind: "choice", options: [["female", "Female"], ["male", "Male"]], known: "female" },
      {
        key: "african_american",
        label: "African American",
        kind: "yesno",
        help: "The published kidney equation includes this, so we ask only for that estimate.",
      },
      {
        key: "smoking",
        label: "Smoking",
        kind: "choice",
        options: [["never", "Never"], ["former", "Used to"], ["current", "Yes, now"]],
        known: "ever_smoked",
      },
    ],
  },
  {
    title: "Test results",
    fields: [
      { key: "systolic_bp", label: "Blood pressure, top number", kind: "number", unit: "mm Hg", known: "sbp" },
      { key: "total_cholesterol", label: "Total cholesterol", kind: "number", unit: "mg/dL", known: "total_cholesterol" },
      { key: "hdl", label: "HDL cholesterol", kind: "number", unit: "mg/dL", help: "The \"good\" cholesterol, on most cholesterol reports." },
      { key: "creatinine", label: "Creatinine", kind: "number", unit: "mg/dL", step: "0.01", help: "From a kidney blood test. We use it to work out your kidney function (eGFR).", known: "creatinine" },
      { key: "bmi", label: "BMI", kind: "number", unit: "kg/m²", step: "0.1", known: "bmi" },
      { key: "hba1c", label: "HbA1c", kind: "number", unit: "%", step: "0.1", help: "Your average blood sugar over about 3 months." },
      { key: "uacr", label: "Urine albumin (UACR)", kind: "number", unit: "mg/g", step: "0.1", help: "Urine albumin-to-creatinine ratio, from a urine test." },
    ],
  },
  {
    title: "Conditions and medicine",
    fields: [
      { key: "diabetes", label: "Diagnosed with diabetes", kind: "yesno", known: "diabetes" },
      {
        key: "diabetes_medicine",
        label: "Diabetes medicine",
        kind: "choice",
        options: [["none", "None"], ["oral", "Tablets"], ["insulin", "Insulin"]],
        showIf: (v) => v.diabetes === true,
      },
      { key: "high_bp", label: "Told you have high blood pressure", kind: "yesno", known: "high_bp" },
      { key: "bp_medicine", label: "Take blood pressure medicine", kind: "yesno" },
      { key: "statin", label: "Take cholesterol medicine (a statin)", kind: "yesno" },
      { key: "heart_disease", label: "Had heart disease or a stroke", kind: "yesno", known: "heart_disease" },
    ],
  },
];

type Draft = { [K in ProfileField]: ProfileValues[K] | string };

function knownText(def: FieldDef, k: KnownValue): string {
  let v: string;
  if (def.known === "female") v = k.value ? "Female" : "Male";
  else if (def.known === "ever_smoked") v = k.value ? "Smoked at some point" : "Never smoked";
  else if (typeof k.value === "boolean") v = k.value ? "Yes" : "No";
  else v = `${k.value}${def.unit ? ` ${def.unit}` : ""}`;
  return `From your ${k.source}: ${v}`;
}

function ProfileForm({
  profile,
  needed,
  focusField,
  onSaved,
}: {
  profile: ProfileResponse;
  needed: Set<ProfileField>;
  focusField: ProfileField | null;
  onSaved: (p: ProfileResponse) => void;
}) {
  const initial = () => ({ ...profile.values }) as Draft;
  const [draft, setDraft] = useState<Draft>(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const formRef = useRef<HTMLFormElement>(null);

  useEffect(() => setDraft(initial()), [profile]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!focusField) return;
    const el = formRef.current?.querySelector<HTMLElement>(`[data-field="${focusField}"]`);
    el?.focus({ preventScroll: true });
  }, [focusField]);

  const set = (key: ProfileField, value: Draft[ProfileField]) => {
    setSaved(false);
    setDraft((d) => ({ ...d, [key]: value }));
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const body: Partial<Record<ProfileField, unknown>> = {};
    for (const g of GROUPS) {
      for (const f of g.fields) {
        const raw = draft[f.key];
        let value: unknown = raw;
        if (f.kind === "number") {
          const s = String(raw ?? "").trim();
          value = s === "" ? null : Number(s);
          if (value !== null && !Number.isFinite(value)) {
            setError(`${f.label} needs to be a number.`);
            return;
          }
        }
        if (value !== profile.values[f.key]) body[f.key] = value ?? null;
      }
    }
    if (draft.diabetes !== true && profile.values.diabetes_medicine !== null) {
      body.diabetes_medicine = null;
    }
    setBusy(true);
    try {
      const next = await api.updateProfile(body as Partial<ProfileValues>);
      setSaved(true);
      onSaved(next);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <form ref={formRef} onSubmit={submit} className="mt-8">
      {GROUPS.map((g) => (
        <fieldset key={g.title} className="mb-8">
          <legend className="eyebrow mb-2">{g.title}</legend>
          <ul className="border-t border-line">
            {g.fields
              .filter((f) => !f.showIf || f.showIf(draft))
              .map((f) => {
                const known = f.known ? profile.known_from_checks[f.known] : undefined;
                const isNeeded = needed.has(f.key);
                return (
                  <li
                    key={f.key}
                    className="grid gap-3 border-b border-line px-1 py-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,20rem)] sm:items-center sm:gap-6"
                  >
                    <div className="min-w-0">
                      <label
                        htmlFor={`pf-${f.key}`}
                        className="flex items-center gap-2 text-sm font-medium text-ink"
                      >
                        {f.label}
                        {isNeeded && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-attention-soft px-2 py-0.5 text-[0.7rem] font-medium text-ink">
                            <span aria-hidden className="h-1.5 w-1.5 rounded-full bg-attention" />
                            Needed
                          </span>
                        )}
                      </label>
                      {f.help && <p className="mt-0.5 text-xs text-muted">{f.help}</p>}
                      {known && <p className="mt-0.5 text-xs text-steady">{knownText(f, known)}</p>}
                    </div>
                    <Control def={f} value={draft[f.key]} onChange={(v) => set(f.key, v)} />
                  </li>
                );
              })}
          </ul>
        </fieldset>
      ))}

      <div className="flex flex-wrap items-center gap-3">
        <button type="submit" className="btn-primary" disabled={busy}>
          {busy ? "Saving…" : "Save and update"}
        </button>
        {saved && <span className="text-sm text-steady">Saved. Your picture is up to date.</span>}
        {error && <span className="text-sm text-caution">{error}</span>}
      </div>
      <p className="mt-4 max-w-prose text-xs text-muted">
        A value from a check is used unless you enter a newer one here.
      </p>
    </form>
  );
}

function Control({
  def,
  value,
  onChange,
}: {
  def: FieldDef;
  value: Draft[ProfileField];
  onChange: (v: Draft[ProfileField]) => void;
}) {
  const id = `pf-${def.key}`;
  if (def.kind === "number") {
    return (
      <div className="flex items-center gap-2">
        <input
          id={id}
          data-field={def.key}
          className="input tnum"
          inputMode="decimal"
          type="number"
          step={def.step ?? "1"}
          value={value === null || value === undefined ? "" : String(value)}
          onChange={(e) => onChange(e.target.value)}
        />
        {def.unit && <span className="w-16 shrink-0 text-xs text-muted">{def.unit}</span>}
      </div>
    );
  }
  const options: [string | boolean, string][] =
    def.kind === "yesno" ? [[true, "Yes"], [false, "No"]] : def.options!;
  return (
    <div role="radiogroup" aria-labelledby={id} id={id} className="flex flex-wrap gap-1.5">
      {options.map(([v, label], i) => {
        const on = value === v;
        return (
          <button
            key={String(v)}
            type="button"
            role="radio"
            aria-checked={on}
            data-field={i === 0 ? def.key : undefined}
            onClick={() => onChange(on ? null : (v as Draft[ProfileField]))}
            className={`rounded-full border px-3.5 py-1.5 text-sm transition-colors ${
              on
                ? "border-ink bg-ink text-canvas"
                : "border-line text-body hover:border-ink hover:text-ink"
            }`}
          >
            {label}
          </button>
        );
      })}
    </div>
  );
}
